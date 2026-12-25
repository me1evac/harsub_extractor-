"""PySide6 application for HardSub Extractor.

Features:
- Editable JSON localization (`<project>/locales/en.json`, `vi.json`).
- Dark / Light mode switcher inspired by SubtitleKit's slate & emerald aesthetic.
- Confidence >= 0.80 is auto-approved (no "Verified" status); Approve buttons
  disable automatically when nothing needs approval.
"""

from __future__ import annotations

import math
import os
import re
import sys
import threading
from pathlib import Path

from PySide6.QtCore import (
    QEasingCurve,
    QPointF,
    QPropertyAnimation,
    QRectF,
    Qt,
    QThread,
    Property,
    Signal,
)
from PySide6.QtGui import QAction, QColor, QFont, QIcon, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSlider,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QToolButton,
    QVBoxLayout,
    QWidget,
    QWidgetAction,
)

from ..exporters import export_srt, export_txt, format_srt_timestamp, load_session, save_session
from ..i18n import Translator
from ..models import (
    ExtractionConfig,
    ExtractionStats,
    ReviewStatus,
    ROIRect,
    ScriptMode,
    SubtitleSegment,
)
from ..pipeline import VideoInfo, extract_subtitles, inspect_video, read_frame_at
from .roi_canvas import ROICanvas

_FONT_FAMILY = "Arial"
_FONT_SCALE = 1.03


def _scaled_size(base_size: int) -> int:
    return int(math.ceil(base_size * _FONT_SCALE))


_THEMES = {
    # Apple Human Interface Guidelines semantic palette (dark & light)
    # with accessible >= 4.5:1 text/button contrast per apple-design-skill tokens.md
    "dark": {
        "bg": "#0b0b0d",
        "surface": "#1c1c1e",
        "alt": "#242426",
        "alt2": "#1c1c1e",
        "border": "#38383a",
        "text": "#f5f5f7",
        "muted": "#aeaeb2",
        "accent": "#30d158",
        "accent_hover": "#28b84c",
        "accent_text": "#04210b",
        "btn_bg": "#2c2c2e",
        "btn_hover": "#3a3a3c",
        "btn_disabled_bg": "#1c1c1e",
        "btn_disabled_fg": "#636366",
        "seg_track": "#2c2c2e",
        "seg_sel": "#48484a",
        "red_fill": "#d83b31",
        "red_hover": "#e14a40",
        "thumb_bg": "#000000",
        "sel_bg": "#1e3a28",
        "sel_fg": "#ffffff",
        "amber_bg": "#2d220a",
        "amber_fg": "#ffd60a",
        "amber_border": "#8f6b00",
        "green_bg": "#1c1c1e",
        "green_fg": "#4ad968",
    },
    "light": {
        "bg": "#f2f2f7",
        "surface": "#ffffff",
        "alt": "#ffffff",
        "alt2": "#f8f8fb",
        "border": "#d1d1d6",
        "text": "#1d1d1f",
        "muted": "#515158",
        "accent": "#187a35",
        "accent_hover": "#12632a",
        "accent_text": "#ffffff",
        "btn_bg": "#e5e5ea",
        "btn_hover": "#d7d7dd",
        "btn_disabled_bg": "#f2f2f7",
        "btn_disabled_fg": "#8e8e93",
        "seg_track": "#e5e5ea",
        "seg_sel": "#ffffff",
        "red_fill": "#de332a",
        "red_hover": "#c72a22",
        "thumb_bg": "#e5e5ea",
        "sel_bg": "#d6f5de",
        "sel_fg": "#0b3d18",
        "amber_bg": "#fff4d6",
        "amber_fg": "#7a4f00",
        "amber_border": "#d49400",
        "green_bg": "#ffffff",
        "green_fg": "#157a34",
    },
}


def _build_stylesheet(theme_name: str) -> str:
    p = _THEMES[theme_name]
    return f"""
QWidget {{
    background-color: {p['bg']};
    color: {p['text']};
    font-family: "Arial", "Noto Sans CJK SC", "Noto Sans CJK TC", "WenQuanYi Zen Hei", sans-serif;
    font-size: {_scaled_size(12)}px;
    font-weight: bold;
}}
QFrame#TopBar, QFrame#Card {{
    background-color: {p['surface']};
    border: 1px solid {p['border']};
    border-radius: 10px;
}}
QFrame#InfoBox {{
    background-color: {p['alt']};
    border: 1px solid {p['border']};
    border-radius: 8px;
}}
QFrame#Divider {{
    background-color: {p['border']};
    border: none;
}}
QLabel {{
    background: transparent;
    border: none;
}}
QLabel#Brand {{
    color: {p['text']};
    font-size: {_scaled_size(14)}px;
    letter-spacing: 0.4px;
}}
QLabel#Muted {{
    color: {p['muted']};
    font-size: {_scaled_size(11)}px;
}}
QLabel#SectionTitle {{
    color: {p['muted']};
    font-size: {_scaled_size(11)}px;
    letter-spacing: 0.8px;
}}
QLabel#ValueAccent {{
    color: {p['accent']};
    font-size: {_scaled_size(13)}px;
}}
QLabel#ThumbBox {{
    background-color: {p['thumb_bg']};
    border: 1px solid {p['border']};
    border-radius: 8px;
    color: {p['muted']};
}}
QPushButton, QToolButton {{
    background-color: {p['btn_bg']};
    color: {p['text']};
    border: 1px solid {p['border']};
    border-radius: 6px;
    padding: 6px 12px;
    min-height: 18px;
    font-size: {_scaled_size(12)}px;
    font-weight: bold;
}}
QPushButton:hover, QToolButton:hover {{
    background-color: {p['btn_hover']};
}}
QToolButton::menu-indicator {{
    image: none;
    width: 0px;
}}
QMenu {{
    background-color: {p['surface']};
    color: {p['text']};
    border: 1px solid {p['border']};
    border-radius: 10px;
    padding: 6px;
}}
QMenu::item {{
    padding: 7px 24px 7px 12px;
    border-radius: 6px;
}}
QMenu::item:selected {{
    background-color: {p['sel_bg']};
    color: {p['sel_fg']};
}}
QMenu::separator {{
    height: 1px;
    background: {p['border']};
    margin: 5px 8px;
}}
QPushButton:disabled {{
    background-color: {p['btn_disabled_bg']};
    color: {p['btn_disabled_fg']};
    border-color: {p['border']};
}}
QPushButton#Primary {{
    background-color: {p['accent']};
    color: {p['accent_text']};
    border: 1px solid {p['accent']};
}}
QPushButton#Primary:hover {{
    background-color: {p['accent_hover']};
    border-color: {p['accent_hover']};
}}
QPushButton#Primary:disabled {{
    background-color: {p['btn_disabled_bg']};
    color: {p['btn_disabled_fg']};
    border-color: {p['border']};
}}
QPushButton#Danger {{
    background-color: {p['red_fill']};
    color: #ffffff;
    border: 1px solid {p['red_fill']};
}}
QPushButton#Danger:hover {{
    background-color: {p['red_hover']};
    border-color: {p['red_hover']};
}}
QPushButton#TabActive {{
    background-color: {p['seg_sel']};
    color: {p['text']};
    border: 1px solid {p['border']};
}}
QPushButton#FilterAmber {{
    background-color: {p['amber_bg']};
    color: {p['amber_fg']};
    border: 1px solid {p['amber_border']};
}}
QLineEdit, QTextEdit {{
    background-color: {p['alt']};
    color: {p['text']};
    border: 1px solid {p['border']};
    border-radius: 6px;
    padding: 5px 8px;
    selection-background-color: {p['sel_bg']};
    selection-color: {p['sel_fg']};
}}
QTextEdit {{
    font-family: "Noto Sans CJK SC", "Noto Sans CJK TC", "Arial", sans-serif;
    font-size: {_scaled_size(15)}px;
    font-weight: bold;
    border-radius: 8px;
}}
QTableWidget {{
    background-color: {p['surface']};
    alternate-background-color: {p['alt2']};
    gridline-color: {p['border']};
    border: 1px solid {p['border']};
    border-radius: 10px;
    font-family: "Noto Sans CJK SC", "Noto Sans CJK TC", "Arial", sans-serif;
    font-size: {_scaled_size(12)}px;
    font-weight: bold;
    selection-background-color: {p['sel_bg']};
    selection-color: {p['sel_fg']};
}}
QHeaderView::section {{
    background-color: {p['surface']};
    color: {p['muted']};
    border: none;
    border-bottom: 1px solid {p['border']};
    border-right: 1px solid {p['border']};
    padding: 7px 6px;
    font-size: {_scaled_size(11)}px;
    font-weight: bold;
}}
QProgressBar {{
    background-color: {p['seg_track']};
    border: none;
    border-radius: 4px;
    height: 8px;
    text-align: center;
}}
QProgressBar::chunk {{
    background-color: {p['accent']};
    border-radius: 4px;
}}
QSlider::groove:horizontal {{
    height: 4px;
    background: {p['seg_track']};
    border-radius: 2px;
}}
QSlider::sub-page:horizontal {{
    background: {p['accent']};
    border-radius: 2px;
}}
QSlider::handle:horizontal {{
    background: #ffffff;
    border: 1px solid {p['border']};
    width: 16px;
    height: 16px;
    margin: -6px 0;
    border-radius: 8px;
}}
QCheckBox {{
    spacing: 7px;
    background: transparent;
}}
QCheckBox::indicator {{
    width: 17px;
    height: 17px;
    border: 1px solid {p['muted']};
    border-radius: 4px;
    background: {p['alt']};
}}
QCheckBox::indicator:checked {{
    background: {p['accent']};
    border-color: {p['accent']};
}}
"""


_SRT_TIME_RE = re.compile(r"^(\d+):(\d{2}):(\d{2})[,.](\d{1,3})$")


def _sensitivity_to_threshold(sensitivity: int) -> float:
    """Map user Sensitivity (1..20, capped at 20) to grayscale diff threshold.

    1  -> 10.0 (skips most frames, fastest on weak CPUs)
    15 -> 3.0  (balanced default for hardcoded Chinese subtitles)
    20 -> 0.5  (most sensitive, catches tiny 1-char/faint changes)
    """
    clamped = max(1, min(20, int(round(sensitivity))))
    return round(10.5 - (clamped * 0.5), 2)


def _parse_srt_timestamp(raw: str) -> int | None:
    m = _SRT_TIME_RE.match(raw.strip())
    if not m:
        return None
    h, mn, s, ms = int(m.group(1)), int(m.group(2)), int(m.group(3)), m.group(4)
    ms_int = int(ms.ljust(3, "0")[:3])
    return ((h * 3600) + (mn * 60) + s) * 1000 + ms_int


def _format_duration_short(ms: int) -> str:
    sec = max(0, int(ms // 1000))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def _normalize_status(status: ReviewStatus) -> ReviewStatus:
    """Collapse legacy VERIFIED status to APPROVED (only Approved / To check remain)."""
    if status == ReviewStatus.VERIFIED:
        return ReviewStatus.APPROVED
    return status


def _make_gear_icon(color_hex: str, size: int = 20) -> QIcon:
    """Draw a crisp vector-style gear icon with no external assets."""
    pix = QPixmap(size, size)
    pix.fill(Qt.GlobalColor.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    c = QColor(color_hex)
    cx = cy = size / 2.0

    # Teeth
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(c)
    for i in range(8):
        angle = i * 45.0
        p.save()
        p.translate(cx, cy)
        p.rotate(angle)
        p.drawRect(QRectF(-1.7, -(size * 0.44), 3.4, size * 0.22))
        p.restore()

    # Outer ring
    p.drawEllipse(QPointF(cx, cy), size * 0.30, size * 0.30)
    # Inner hole
    p.setCompositionMode(QPainter.CompositionMode.CompositionMode_Clear)
    p.drawEllipse(QPointF(cx, cy), size * 0.14, size * 0.14)
    p.end()
    return QIcon(pix)


def _make_bulb_icon(*, lit: bool, color_hex: str, size: int = 20) -> QIcon:
    """Draw a crisp lightbulb icon (filled amber when light mode is active)."""
    pix = QPixmap(size, size)
    pix.fill(Qt.GlobalColor.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    cx = size / 2.0

    stroke = QColor("#d97706") if lit else QColor(color_hex)
    fill = QColor("#fbbf24") if lit else Qt.BrushStyle.NoBrush
    p.setPen(QPen(stroke, 1.6))
    p.setBrush(fill)

    # Glass bulb
    p.drawEllipse(QPointF(cx, size * 0.36), size * 0.24, size * 0.24)
    # Base screw lines
    p.setPen(QPen(QColor(color_hex), 1.6))
    p.drawLine(QPointF(cx - 3.2, size * 0.68), QPointF(cx + 3.2, size * 0.68))
    p.drawLine(QPointF(cx - 2.6, size * 0.80), QPointF(cx + 2.6, size * 0.80))

    # Subtle rays when lit
    if lit:
        p.setPen(QPen(QColor("#f59e0b"), 1.3))
        p.drawLine(QPointF(cx, 1.0), QPointF(cx, 2.8))
        p.drawLine(QPointF(2.0, size * 0.36), QPointF(3.8, size * 0.36))
        p.drawLine(QPointF(size - 3.8, size * 0.36), QPointF(size - 2.0, size * 0.36))
    p.end()
    return QIcon(pix)


class _SlideToggleSwitch(QWidget):
    """Animated pill toggle switch matching the reference image (check / cross)."""

    toggled = Signal(bool)

    def __init__(self, checked: bool = False, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedSize(50, 26)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._checked = checked
        self._offset = 1.0 if checked else 0.0
        self._anim = QPropertyAnimation(self, b"thumb_offset", self)
        self._anim.setDuration(150)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)

    def isChecked(self) -> bool:
        return self._checked

    def setChecked(self, state: bool, *, animate: bool = True) -> None:
        if self._checked == state:
            return
        self._checked = state
        target = 1.0 if state else 0.0
        if animate:
            self._anim.stop()
            self._anim.setStartValue(self._offset)
            self._anim.setEndValue(target)
            self._anim.start()
        else:
            self._offset = target
            self.update()

    def _get_offset(self) -> float:
        return self._offset

    def _set_offset(self, val: float) -> None:
        self._offset = val
        self.update()

    thumb_offset = Property(float, _get_offset, _set_offset)

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.setChecked(not self._checked, animate=True)
            self.toggled.emit(self._checked)

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w, h = float(self.width()), float(self.height())
        radius = h / 2.0

        # Track color interpolates smoothly between dark slate and emerald green
        off_c = QColor("#3f4451")
        on_c = QColor("#00c885")
        t = max(0.0, min(1.0, self._offset))
        track = QColor(
            int(off_c.red() + (on_c.red() - off_c.red()) * t),
            int(off_c.green() + (on_c.green() - off_c.green()) * t),
            int(off_c.blue() + (on_c.blue() - off_c.blue()) * t),
        )
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(track)
        p.drawRoundedRect(QRectF(0, 0, w, h), radius, radius)

        # Draw subtle check mark (left) when ON, or cross (right) when OFF
        if t > 0.5:
            pen = QPen(QColor(255, 255, 255, int(255 * min(1.0, (t - 0.5) * 2.0))), 2.4)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            p.setPen(pen)
            p.drawLine(QPointF(10.0, h * 0.52), QPointF(13.5, h * 0.66))
            p.drawLine(QPointF(13.5, h * 0.66), QPointF(20.0, h * 0.34))
        else:
            alpha = int(210 * min(1.0, (0.5 - t) * 2.0))
            pen = QPen(QColor(30, 33, 40, alpha), 2.4)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            p.setPen(pen)
            p.drawLine(QPointF(w - 19.0, h * 0.34), QPointF(w - 10.5, h * 0.66))
            p.drawLine(QPointF(w - 10.5, h * 0.34), QPointF(w - 19.0, h * 0.66))

        # Circular sliding thumb
        margin = 3.0
        thumb_d = h - margin * 2.0
        thumb_x = margin + (w - thumb_d - margin * 2.0) * t
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#f1f5f9"))
        p.drawEllipse(QRectF(thumb_x, margin, thumb_d, thumb_d))
        p.end()


class _ExtractWorker(QThread):
    progress = Signal(object)
    finished_ok = Signal(object, object)
    failed = Signal(str)

    def __init__(
        self,
        video_path: str,
        config: ExtractionConfig,
        stop_event: threading.Event,
        pause_event: threading.Event,
    ) -> None:
        super().__init__()
        self._video_path = video_path
        self._config = config
        self._stop_event = stop_event
        self._pause_event = pause_event

    def run(self) -> None:
        try:
            checkpoint_path = Path.cwd() / ".hardsub_cache" / "autosave_session.json"
            segments, stats = extract_subtitles(
                self._video_path,
                self._config,
                progress_cb=lambda s: self.progress.emit(s),
                stop_event=self._stop_event,
                pause_event=self._pause_event,
                checkpoint_path=checkpoint_path,
            )
            self.finished_ok.emit(segments, stats)
        except Exception as exc:
            self.failed.emit(str(exc))


class HardSubApp(QMainWindow):
    """Minimal SubtitleKit-style GUI with EN/VI JSON i18n and Dark/Light mode."""

    def __init__(self) -> None:
        super().__init__()
        self._i18n = Translator("en")
        self._theme = "dark"

        self.resize(1240, 780)
        self.setMinimumSize(980, 640)

        self._video_path: str = ""
        self._video_info: VideoInfo | None = None
        self._segments: list[SubtitleSegment] = []
        self._row_to_seg_idx: list[int] = []
        self._selected_seg_idx: int | None = None
        self._filter_mode = "all"
        self._is_paused = False
        self._last_done_stats: ExtractionStats | None = None

        self._worker: _ExtractWorker | None = None
        self._stop_event = threading.Event()
        self._pause_event = threading.Event()

        self._build_ui()
        self._apply_theme()
        self._apply_translations()
        self._switch_tab("extract")
        self._update_approve_buttons()

    def _t(self, key: str, **kwargs) -> str:
        return self._i18n.t(key, **kwargs)

    # ------------------------------------------------------------------ UI Build
    def _build_ui(self) -> None:
        root = QWidget()
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        outer.setContentsMargins(16, 16, 16, 16)
        outer.setSpacing(12)

        # Top toolbar
        top = QFrame()
        top.setObjectName("TopBar")
        top_layout = QHBoxLayout(top)
        top_layout.setContentsMargins(16, 10, 14, 10)
        top_layout.setSpacing(8)

        self._brand_lbl = QLabel()
        self._brand_lbl.setObjectName("Brand")
        top_layout.addWidget(self._brand_lbl)
        top_layout.addSpacing(10)

        self._btn_open = QPushButton()
        self._btn_open.setObjectName("Primary")
        self._btn_open.clicked.connect(self._open_video)
        top_layout.addWidget(self._btn_open)

        self._btn_load = QPushButton()
        self._btn_load.clicked.connect(self._load_session)
        top_layout.addWidget(self._btn_load)

        self._btn_save = QPushButton()
        self._btn_save.clicked.connect(self._save_session)
        top_layout.addWidget(self._btn_save)

        self._video_label = QLabel()
        self._video_label.setObjectName("Muted")
        top_layout.addSpacing(10)
        top_layout.addWidget(self._video_label, 1)

        # Single gear options dropdown (Theme lightbulb + Language switcher)
        self._btn_options = QToolButton()
        self._btn_options.setFixedSize(36, 32)
        self._btn_options.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self._options_menu = QMenu(self)
        self._btn_options.setMenu(self._options_menu)
        self._rebuild_options_menu()
        top_layout.addWidget(self._btn_options)

        self._tab_btn_extract = QPushButton()
        self._tab_btn_extract.clicked.connect(lambda: self._switch_tab("extract"))
        top_layout.addWidget(self._tab_btn_extract)

        self._tab_btn_review = QPushButton()
        self._tab_btn_review.clicked.connect(lambda: self._switch_tab("review"))
        top_layout.addWidget(self._tab_btn_review)

        outer.addWidget(top)

        self._stack = QStackedWidget()
        self._stack.addWidget(self._build_extract_view())
        self._stack.addWidget(self._build_review_view())
        outer.addWidget(self._stack, 1)

    def _switch_tab(self, name: str) -> None:
        if name == "extract":
            self._stack.setCurrentIndex(0)
            self._tab_btn_extract.setObjectName("TabActive")
            self._tab_btn_review.setObjectName("")
        else:
            self._stack.setCurrentIndex(1)
            self._tab_btn_review.setObjectName("TabActive")
            self._tab_btn_extract.setObjectName("")
        for b in (self._tab_btn_extract, self._tab_btn_review):
            b.style().unpolish(b)
            b.style().polish(b)

    def _rebuild_options_menu(self) -> None:
        self._options_menu.clear()
        fg = _THEMES[self._theme]["text"]
        self._btn_options.setIcon(_make_gear_icon(fg, size=20))

        # Theme row: lightbulb icon + animated pill slide toggle (checked = Light mode)
        theme_row = QWidget()
        theme_row.setStyleSheet("background: transparent;")
        tr_layout = QHBoxLayout(theme_row)
        tr_layout.setContentsMargins(10, 6, 10, 6)
        tr_layout.setSpacing(10)

        self._theme_bulb_lbl = QLabel()
        self._theme_bulb_lbl.setPixmap(
            _make_bulb_icon(lit=(self._theme == "light"), color_hex=fg, size=20).pixmap(20, 20)
        )
        tr_layout.addWidget(self._theme_bulb_lbl)
        tr_layout.addStretch()

        self._theme_toggle = _SlideToggleSwitch(checked=(self._theme == "light"), parent=theme_row)
        self._theme_toggle.toggled.connect(
            lambda is_light: self._set_theme("light" if is_light else "dark", rebuild_menu=False)
        )
        tr_layout.addWidget(self._theme_toggle)

        theme_action = QWidgetAction(self._options_menu)
        theme_action.setDefaultWidget(theme_row)
        self._options_menu.addAction(theme_action)

        self._options_menu.addSeparator()

        # Language entries loaded dynamically from locales/*.json
        for lang_code in self._i18n.available_languages():
            label = lang_code.upper()
            lang_file = self._i18n.locales_dir / f"{lang_code}.json"
            if lang_file.exists():
                try:
                    import json

                    data = json.loads(lang_file.read_text(encoding="utf-8"))
                    if isinstance(data, dict) and data.get("_language_name"):
                        label = str(data["_language_name"])
                except Exception:
                    pass
            act = QAction(label, self._options_menu)
            act.setCheckable(True)
            act.setChecked(lang_code == self._i18n.lang)
            act.triggered.connect(lambda _checked=False, code=lang_code: self._set_language(code))
            self._options_menu.addAction(act)

    def _set_language(self, lang_code: str) -> None:
        self._i18n.set_language(lang_code)
        self._apply_translations()
        self._rebuild_options_menu()

    def _set_theme(self, theme: str, *, rebuild_menu: bool = True) -> None:
        if theme != self._theme:
            self._theme = theme
            self._apply_theme(rebuild_menu=rebuild_menu)

    def _toggle_theme(self) -> None:
        self._set_theme("light" if self._theme == "dark" else "dark")

    def _apply_theme(self, *, rebuild_menu: bool = True) -> None:
        app = QApplication.instance()
        if app is not None:
            app.setStyleSheet(_build_stylesheet(self._theme))
        self._roi_canvas.set_theme(self._theme == "dark")
        fg = _THEMES[self._theme]["text"]
        self._btn_options.setIcon(_make_gear_icon(fg, size=20))
        if rebuild_menu:
            self._rebuild_options_menu()
        elif hasattr(self, "_theme_bulb_lbl"):
            self._theme_bulb_lbl.setPixmap(
                _make_bulb_icon(lit=(self._theme == "light"), color_hex=fg, size=20).pixmap(20, 20)
            )
        self._refresh_table()

    def _apply_translations(self) -> None:
        self.setWindowTitle(self._t("app_title"))
        self._brand_lbl.setText(self._t("brand"))
        self._btn_open.setText(self._t("open_video"))
        self._btn_load.setText(self._t("load_session"))
        self._btn_save.setText(self._t("save_session"))
        self._rebuild_options_menu()
        if not self._video_path:
            self._video_label.setText(self._t("no_video"))
        self._tab_btn_extract.setText(self._t("tab_extract"))
        self._tab_btn_review.setText(self._t("tab_review"))

        # Extract view
        self._controls_title_lbl.setText(self._t("controls_title"))
        self._fps_lbl.setText(self._t("sampling_fps"))
        self._fps_hint_lbl.setText(self._t("sampling_fps_hint"))
        self._sens_lbl.setText(self._t("sensitivity"))
        self._sens_hint_lbl.setText(self._t("sensitivity_hint"))
        self._auto_info_lbl.setText(self._t("auto_info"))
        self._btn_start.setText(self._t("start_extraction"))
        self._btn_pause.setText(self._t("resume") if self._is_paused else self._t("pause"))
        self._btn_stop.setText(self._t("stop"))
        self._btn_reset.setText(self._t("reset_box"))
        if self._worker is None or not self._worker.isRunning():
            if self._last_done_stats is not None:
                s = self._last_done_stats
                self._status_lbl.setText(
                    self._t(
                        "done_status",
                        elapsed=f"{s.elapsed_sec:.1f}",
                        found=len(self._segments),
                        flagged=sum(1 for seg in self._segments if seg.status == ReviewStatus.NEEDS_REVIEW),
                        skip=f"{s.skip_rate_pct:.0f}",
                    )
                )
            else:
                self._status_lbl.setText(self._t("ready_status"))

        self._roi_canvas.set_texts(self._t("roi_placeholder"), self._t("roi_badge"))

        # Review view
        self._filter_all_btn.setText(self._t("filter_all"))
        self._btn_approve_all.setText(self._t("approve_all"))
        self._txt_timestamps_cb.setText(self._t("txt_timestamps"))
        self._btn_export_txt.setText(self._t("export_txt"))
        self._btn_export_srt.setText(self._t("export_srt"))
        self._table.setHorizontalHeaderLabels(
            [
                self._t("col_index"),
                self._t("col_start"),
                self._t("col_end"),
                self._t("col_conf"),
                self._t("col_status"),
                self._t("col_text"),
            ]
        )
        self._verify_title_lbl.setText(self._t("verify_title"))
        self._start_lbl.setText(self._t("start_label"))
        self._end_lbl.setText(self._t("end_label"))
        self._btn_approve_next.setText(self._t("approve_next"))
        self._btn_save_edit.setText(self._t("save_edit"))
        self._btn_delete.setText(self._t("delete_btn"))
        self._btn_jump.setText(self._t("jump_frame"))
        if self._selected_seg_idx is None:
            self._thumb_label.setText(self._t("thumb_placeholder"))
        self._refresh_table()

    # ------------------------------------------------------------------ View 1: Extract
    def _build_extract_view(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)

        row = QHBoxLayout()
        row.setSpacing(10)

        left = QFrame()
        left.setObjectName("Card")
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(8, 8, 8, 8)
        left_layout.setSpacing(8)

        self._roi_canvas = ROICanvas()
        left_layout.addWidget(self._roi_canvas, 1)

        scrub = QHBoxLayout()
        scrub.setSpacing(8)
        self._scrub_time_lbl = QLabel("00:00:00")
        self._scrub_time_lbl.setMinimumWidth(76)
        scrub.addWidget(self._scrub_time_lbl)

        self._scrub_slider = QSlider(Qt.Orientation.Horizontal)
        self._scrub_slider.setRange(0, 100)
        self._scrub_slider.valueChanged.connect(self._on_scrub_change)
        scrub.addWidget(self._scrub_slider, 1)

        self._btn_reset = QPushButton()
        self._btn_reset.clicked.connect(
            lambda: self._roi_canvas.set_roi(ROIRect(x=0.06, y=0.78, w=0.88, h=0.17))
        )
        scrub.addWidget(self._btn_reset)
        left_layout.addLayout(scrub)

        row.addWidget(left, 1)

        right = QFrame()
        right.setObjectName("Card")
        right.setFixedWidth(296)
        rl = QVBoxLayout(right)
        rl.setContentsMargins(16, 16, 16, 16)
        rl.setSpacing(10)

        self._controls_title_lbl = QLabel()
        self._controls_title_lbl.setObjectName("SectionTitle")
        rl.addWidget(self._controls_title_lbl)

        # Control 1: Sampling FPS
        fps_hdr = QHBoxLayout()
        self._fps_lbl = QLabel()
        fps_hdr.addWidget(self._fps_lbl)
        fps_hdr.addStretch()
        self._fps_val_lbl = QLabel("2.0")
        self._fps_val_lbl.setObjectName("ValueAccent")
        fps_hdr.addWidget(self._fps_val_lbl)
        rl.addLayout(fps_hdr)

        self._fps_slider = QSlider(Qt.Orientation.Horizontal)
        self._fps_slider.setRange(1, 10)  # * 0.5 -> 0.5 .. 5.0
        self._fps_slider.setValue(4)
        self._fps_slider.valueChanged.connect(
            lambda v: self._fps_val_lbl.setText(f"{v * 0.5:.1f}")
        )
        rl.addWidget(self._fps_slider)

        self._fps_hint_lbl = QLabel()
        self._fps_hint_lbl.setObjectName("Muted")
        self._fps_hint_lbl.setWordWrap(True)
        rl.addWidget(self._fps_hint_lbl)

        divider = QFrame()
        divider.setObjectName("Divider")
        divider.setFixedHeight(1)
        rl.addSpacing(4)
        rl.addWidget(divider)
        rl.addSpacing(4)

        # Control 2: Sensitivity (1..20 capped at 20)
        sens_hdr = QHBoxLayout()
        self._sens_lbl = QLabel()
        sens_hdr.addWidget(self._sens_lbl)
        sens_hdr.addStretch()
        self._sens_val_lbl = QLabel("15 / 20")
        self._sens_val_lbl.setObjectName("ValueAccent")
        sens_hdr.addWidget(self._sens_val_lbl)
        rl.addLayout(sens_hdr)

        self._sens_slider = QSlider(Qt.Orientation.Horizontal)
        self._sens_slider.setRange(1, 20)
        self._sens_slider.setValue(15)
        self._sens_slider.valueChanged.connect(
            lambda v: self._sens_val_lbl.setText(f"{v} / 20")
        )
        rl.addWidget(self._sens_slider)

        self._sens_hint_lbl = QLabel()
        self._sens_hint_lbl.setObjectName("Muted")
        self._sens_hint_lbl.setWordWrap(True)
        rl.addWidget(self._sens_hint_lbl)

        info = QFrame()
        info.setObjectName("InfoBox")
        il = QVBoxLayout(info)
        il.setContentsMargins(12, 10, 12, 10)
        self._auto_info_lbl = QLabel()
        self._auto_info_lbl.setObjectName("Muted")
        self._auto_info_lbl.setWordWrap(True)
        il.addWidget(self._auto_info_lbl)
        rl.addSpacing(4)
        rl.addWidget(info)

        rl.addStretch()

        self._btn_start = QPushButton()
        self._btn_start.setObjectName("Primary")
        self._btn_start.setMinimumHeight(40)
        self._btn_start.clicked.connect(self._start_extraction)
        rl.addWidget(self._btn_start)

        ctrl_row = QHBoxLayout()
        ctrl_row.setSpacing(6)
        self._btn_pause = QPushButton()
        self._btn_pause.setEnabled(False)
        self._btn_pause.clicked.connect(self._toggle_pause)
        ctrl_row.addWidget(self._btn_pause)

        self._btn_stop = QPushButton()
        self._btn_stop.setObjectName("Danger")
        self._btn_stop.setEnabled(False)
        self._btn_stop.clicked.connect(self._stop_extraction)
        ctrl_row.addWidget(self._btn_stop)
        rl.addLayout(ctrl_row)

        row.addWidget(right)
        layout.addLayout(row, 1)

        prog = QFrame()
        prog.setObjectName("Card")
        pl = QVBoxLayout(prog)
        pl.setContentsMargins(12, 10, 12, 10)
        pl.setSpacing(6)

        self._progress_bar = QProgressBar()
        self._progress_bar.setRange(0, 1000)
        self._progress_bar.setValue(0)
        self._progress_bar.setTextVisible(False)
        pl.addWidget(self._progress_bar)

        self._status_lbl = QLabel()
        self._status_lbl.setObjectName("Muted")
        pl.addWidget(self._status_lbl)

        layout.addWidget(prog)
        return page

    # ------------------------------------------------------------------ View 2: Review
    def _build_review_view(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)

        toolbar = QFrame()
        toolbar.setObjectName("Card")
        tb = QHBoxLayout(toolbar)
        tb.setContentsMargins(10, 8, 10, 8)
        tb.setSpacing(6)

        self._filter_all_btn = QPushButton()
        self._filter_all_btn.clicked.connect(lambda: self._set_filter("all"))
        tb.addWidget(self._filter_all_btn)

        self._filter_check_btn = QPushButton()
        self._filter_check_btn.clicked.connect(lambda: self._set_filter("check"))
        tb.addWidget(self._filter_check_btn)
        self._update_filter_buttons()

        tb.addSpacing(8)
        self._counts_lbl = QLabel()
        self._counts_lbl.setObjectName("Muted")
        tb.addWidget(self._counts_lbl)
        tb.addStretch()

        self._btn_approve_all = QPushButton()
        self._btn_approve_all.clicked.connect(self._approve_all_flagged)
        tb.addWidget(self._btn_approve_all)

        self._txt_timestamps_cb = QCheckBox()
        tb.addWidget(self._txt_timestamps_cb)

        self._btn_export_txt = QPushButton()
        self._btn_export_txt.clicked.connect(self._export_txt)
        tb.addWidget(self._btn_export_txt)

        self._btn_export_srt = QPushButton()
        self._btn_export_srt.setObjectName("Primary")
        self._btn_export_srt.clicked.connect(self._export_srt)
        tb.addWidget(self._btn_export_srt)

        layout.addWidget(toolbar)

        split = QHBoxLayout()
        split.setSpacing(10)

        self._table = QTableWidget(0, 6)
        self._table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self._table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._table.verticalHeader().setVisible(False)
        self._table.verticalHeader().setDefaultSectionSize(30)
        hdr = self._table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(5, QHeaderView.ResizeMode.Stretch)
        self._table.itemSelectionChanged.connect(self._on_row_select)
        split.addWidget(self._table, 3)

        editor = QFrame()
        editor.setObjectName("Card")
        el = QVBoxLayout(editor)
        el.setContentsMargins(14, 14, 14, 14)
        el.setSpacing(8)

        self._verify_title_lbl = QLabel()
        self._verify_title_lbl.setObjectName("SectionTitle")
        el.addWidget(self._verify_title_lbl)

        self._thumb_label = QLabel()
        self._thumb_label.setObjectName("ThumbBox")
        self._thumb_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._thumb_label.setMinimumHeight(112)
        el.addWidget(self._thumb_label)

        self._reason_label = QLabel("")
        self._reason_label.setWordWrap(True)
        el.addWidget(self._reason_label)

        ts_grid = QGridLayout()
        ts_grid.setSpacing(6)
        self._start_lbl = QLabel()
        ts_grid.addWidget(self._start_lbl, 0, 0)
        self._edit_start = QLineEdit()
        ts_grid.addWidget(self._edit_start, 0, 1)
        self._end_lbl = QLabel()
        ts_grid.addWidget(self._end_lbl, 0, 2)
        self._edit_end = QLineEdit()
        ts_grid.addWidget(self._edit_end, 0, 3)
        el.addLayout(ts_grid)

        self._edit_text = QTextEdit()
        el.addWidget(self._edit_text, 1)

        btns = QGridLayout()
        btns.setSpacing(6)
        self._btn_approve_next = QPushButton()
        self._btn_approve_next.setObjectName("Primary")
        self._btn_approve_next.clicked.connect(self._approve_and_next)
        btns.addWidget(self._btn_approve_next, 0, 0)

        self._btn_save_edit = QPushButton()
        self._btn_save_edit.clicked.connect(self._save_current_edit)
        btns.addWidget(self._btn_save_edit, 0, 1)

        self._btn_delete = QPushButton()
        self._btn_delete.setObjectName("Danger")
        self._btn_delete.clicked.connect(self._delete_current)
        btns.addWidget(self._btn_delete, 1, 0)

        self._btn_jump = QPushButton()
        self._btn_jump.clicked.connect(self._jump_to_selected_frame)
        btns.addWidget(self._btn_jump, 1, 1)
        el.addLayout(btns)

        split.addWidget(editor, 2)
        layout.addLayout(split, 1)
        return page

    def _set_filter(self, mode: str) -> None:
        self._filter_mode = mode
        self._update_filter_buttons()
        self._refresh_table()

    def _update_filter_buttons(self) -> None:
        if self._filter_mode == "all":
            self._filter_all_btn.setObjectName("TabActive")
            self._filter_check_btn.setObjectName("")
        else:
            self._filter_all_btn.setObjectName("")
            self._filter_check_btn.setObjectName("FilterAmber")
        for b in (self._filter_all_btn, self._filter_check_btn):
            b.style().unpolish(b)
            b.style().polish(b)

    def _update_approve_buttons(self) -> None:
        """Disable Approve All when nothing needs approval; disable Approve & Next on already-approved rows."""
        flagged = sum(1 for s in self._segments if s.status == ReviewStatus.NEEDS_REVIEW)
        self._btn_approve_all.setEnabled(flagged > 0)

        can_approve_row = False
        if self._selected_seg_idx is not None and 0 <= self._selected_seg_idx < len(self._segments):
            can_approve_row = (
                self._segments[self._selected_seg_idx].status == ReviewStatus.NEEDS_REVIEW
            )
        self._btn_approve_next.setEnabled(can_approve_row)

    # ------------------------------------------------------------------ Video Loading
    def _open_video(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            self._t("open_video"),
            "",
            "Video files (*.mp4 *.mkv *.avi *.mov *.webm *.flv *.ts *.wmv);;All files (*.*)",
        )
        if path:
            self._load_video_path(path)

    def _load_video_path(self, path: str) -> None:
        try:
            info = inspect_video(path)
        except Exception as exc:
            QMessageBox.critical(self, self._t("dlg_video_error"), str(exc))
            return
        self._video_path = path
        self._video_info = info
        dur = _format_duration_short(info.duration_ms)
        self._video_label.setText(
            f"{Path(path).name}  ·  {info.width}×{info.height}  ·  {info.fps:.2f} fps  ·  {dur}"
        )
        self._scrub_slider.blockSignals(True)
        self._scrub_slider.setRange(0, max(1, info.duration_ms))
        preview_ms = min(info.duration_ms // 10, 10_000) if info.duration_ms else 0
        self._scrub_slider.setValue(preview_ms)
        self._scrub_slider.blockSignals(False)
        self._show_preview_at(preview_ms)
        self._switch_tab("extract")

    def _on_scrub_change(self, value: int) -> None:
        if self._video_path:
            self._show_preview_at(int(value))

    def _show_preview_at(self, timestamp_ms: int) -> None:
        if not self._video_path:
            return
        self._scrub_time_lbl.setText(_format_duration_short(timestamp_ms))
        try:
            frame = read_frame_at(self._video_path, timestamp_ms)
        except Exception:
            return
        self._roi_canvas.set_frame(frame)

    # ------------------------------------------------------------------ Extraction
    def _build_config(self) -> ExtractionConfig:
        sample_fps = max(0.5, min(5.0, self._fps_slider.value() * 0.5))
        sensitivity = max(1, min(20, self._sens_slider.value()))
        return ExtractionConfig(
            sample_fps=sample_fps,
            change_threshold=_sensitivity_to_threshold(sensitivity),
            similarity_threshold=84.0,
            ambiguous_similarity_low=60.0,
            confidence_threshold=0.80,
            min_duration_ms=350,
            target_roi_height=128,
            enhance_contrast=False,
            binarize=False,
            script_mode=ScriptMode.AUTO,
            roi=self._roi_canvas.roi,
            save_thumbnails=True,
            refine_timestamps=True,
        )

    def _start_extraction(self) -> None:
        if not self._video_path:
            QMessageBox.warning(
                self, self._t("dlg_no_video_title"), self._t("dlg_no_video_msg")
            )
            return
        if self._worker is not None and self._worker.isRunning():
            return
        config = self._build_config()

        self._stop_event.clear()
        self._pause_event.clear()
        self._is_paused = False
        self._last_done_stats = None
        self._btn_start.setEnabled(False)
        self._btn_pause.setEnabled(True)
        self._btn_pause.setText(self._t("pause"))
        self._btn_stop.setEnabled(True)
        self._progress_bar.setValue(0)
        self._status_lbl.setText(self._t("loading_ocr"))

        self._worker = _ExtractWorker(
            self._video_path, config, self._stop_event, self._pause_event
        )
        self._worker.progress.connect(self._on_progress)
        self._worker.finished_ok.connect(self._on_done)
        self._worker.failed.connect(self._on_error)
        self._worker.start()

    def _toggle_pause(self) -> None:
        if self._pause_event.is_set():
            self._pause_event.clear()
            self._is_paused = False
            self._btn_pause.setText(self._t("pause"))
        else:
            self._pause_event.set()
            self._is_paused = True
            self._btn_pause.setText(self._t("resume"))

    def _stop_extraction(self) -> None:
        self._stop_event.set()
        self._pause_event.clear()
        self._is_paused = False
        self._btn_stop.setEnabled(False)
        self._status_lbl.setText(self._t("stopping_status"))

    def _on_progress(self, stats: ExtractionStats) -> None:
        frac = (
            min(1.0, stats.current_ms / stats.total_duration_ms)
            if stats.total_duration_ms > 0
            else 0.0
        )
        self._progress_bar.setValue(int(round(frac * 1000)))
        eta_str = "--:--"
        if frac > 0.01 and stats.elapsed_sec > 0.5:
            eta_sec = max(0, int(stats.elapsed_sec * (1.0 - frac) / frac))
            eta_str = f"{eta_sec // 60:02d}:{eta_sec % 60:02d}"
        self._status_lbl.setText(
            self._t(
                "progress_status",
                curr=_format_duration_short(stats.current_ms),
                total=_format_duration_short(stats.total_duration_ms),
                ocr=stats.ocr_calls,
                skip=f"{stats.skip_rate_pct:.0f}",
                eta=eta_str,
            )
        )

    def _on_done(self, segments: list[SubtitleSegment], stats: ExtractionStats) -> None:
        self._btn_start.setEnabled(True)
        self._btn_pause.setEnabled(False)
        self._btn_pause.setText(self._t("pause"))
        self._btn_stop.setEnabled(False)
        self._progress_bar.setValue(1000)
        for seg in segments:
            seg.status = _normalize_status(seg.status)
        self._segments = segments
        self._last_done_stats = stats
        self._refresh_table()
        self._status_lbl.setText(
            self._t(
                "done_status",
                elapsed=f"{stats.elapsed_sec:.1f}",
                found=stats.segments_found,
                flagged=stats.flagged_count,
                skip=f"{stats.skip_rate_pct:.0f}",
            )
        )
        self._switch_tab("review")

    def _on_error(self, message: str) -> None:
        self._btn_start.setEnabled(True)
        self._btn_pause.setEnabled(False)
        self._btn_pause.setText(self._t("pause"))
        self._btn_stop.setEnabled(False)
        self._status_lbl.setText(self._t("error_status", message=message))
        QMessageBox.critical(self, self._t("dlg_extract_error"), message)

    # ------------------------------------------------------------------ Review & Approval
    def _status_text(self, status: ReviewStatus) -> str:
        norm = _normalize_status(status)
        if norm == ReviewStatus.NEEDS_REVIEW:
            return self._t("status_to_check")
        return self._t("status_approved")

    def _refresh_table(self) -> None:
        prev_seg_idx = self._selected_seg_idx
        self._table.blockSignals(True)
        self._table.setRowCount(0)
        self._row_to_seg_idx = []

        p = _THEMES[self._theme]
        review_only = self._filter_mode == "check"
        total = len(self._segments)
        flagged = sum(1 for s in self._segments if s.status == ReviewStatus.NEEDS_REVIEW)
        approved = sum(1 for s in self._segments if _normalize_status(s.status) == ReviewStatus.APPROVED)
        self._filter_check_btn.setText(self._t("filter_to_check", count=flagged))
        self._counts_lbl.setText(
            self._t("counts_label", total=total, flagged=flagged, approved=approved)
        )

        row_to_select: int | None = None
        for idx, seg in enumerate(self._segments):
            seg.status = _normalize_status(seg.status)
            if review_only and seg.status != ReviewStatus.NEEDS_REVIEW:
                continue
            r = self._table.rowCount()
            self._table.insertRow(r)
            self._row_to_seg_idx.append(idx)

            vals = [
                str(idx + 1),
                format_srt_timestamp(seg.start_ms),
                format_srt_timestamp(seg.end_ms),
                f"{seg.confidence:.2f}",
                self._status_text(seg.status),
                seg.text.replace("\n", " / "),
            ]
            if seg.status == ReviewStatus.NEEDS_REVIEW:
                bg_color, fg_color = QColor(p["amber_bg"]), QColor(p["amber_fg"])
            else:
                # Calm Apple-style neutral row for Approved items; green accent on status cell only
                bg_color = QColor(p["surface"] if r % 2 == 0 else p["alt2"])
                fg_color = QColor(p["text"])

            for col, text in enumerate(vals):
                item = QTableWidgetItem(text)
                if col < 5:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                else:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft)
                item.setBackground(bg_color)
                if seg.status == ReviewStatus.APPROVED and col == 4:
                    item.setForeground(QColor(p["green_fg"]))
                else:
                    item.setForeground(fg_color)
                self._table.setItem(r, col, item)

            if prev_seg_idx == idx:
                row_to_select = r

        self._table.blockSignals(False)
        if row_to_select is not None:
            self._table.selectRow(row_to_select)
        self._update_approve_buttons()

    def _on_row_select(self) -> None:
        rows = self._table.selectionModel().selectedRows()
        if not rows:
            return
        r = rows[0].row()
        if 0 <= r < len(self._row_to_seg_idx):
            self._load_segment_into_editor(self._row_to_seg_idx[r])

    def _load_segment_into_editor(self, idx: int) -> None:
        self._selected_seg_idx = idx
        seg = self._segments[idx]
        seg.status = _normalize_status(seg.status)
        self._edit_start.setText(format_srt_timestamp(seg.start_ms))
        self._edit_end.setText(format_srt_timestamp(seg.end_ms))
        self._edit_text.setPlainText(seg.text)

        p = _THEMES[self._theme]
        if seg.reasons and seg.status == ReviewStatus.NEEDS_REVIEW:
            self._reason_label.setText(
                self._t("reason_prefix", reasons=" · ".join(seg.reasons))
            )
            self._reason_label.setStyleSheet(f"color: {p['amber_fg']};")
        else:
            self._reason_label.setText(
                self._t(
                    "status_conf",
                    status=self._status_text(seg.status),
                    conf=f"{seg.confidence:.2f}",
                )
            )
            self._reason_label.setStyleSheet(f"color: {p['green_fg']};")

        if seg.thumbnail_path and os.path.exists(seg.thumbnail_path):
            pix = QPixmap(seg.thumbnail_path)
            if not pix.isNull():
                scaled = pix.scaled(
                    380,
                    104,
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
                self._thumb_label.setPixmap(scaled)
                self._update_approve_buttons()
                return
        self._thumb_label.clear()
        self._thumb_label.setText(self._t("thumb_missing"))
        self._update_approve_buttons()

    def _apply_editor_to_segment(self, seg: SubtitleSegment) -> bool:
        start_ms = _parse_srt_timestamp(self._edit_start.text())
        end_ms = _parse_srt_timestamp(self._edit_end.text())
        if start_ms is None or end_ms is None or end_ms <= start_ms:
            QMessageBox.warning(
                self, self._t("dlg_invalid_ts_title"), self._t("dlg_invalid_ts_msg")
            )
            return False
        seg.start_ms = start_ms
        seg.end_ms = end_ms
        seg.text = self._edit_text.toPlainText().strip()
        return True

    def _save_current_edit(self) -> None:
        if self._selected_seg_idx is None:
            return
        if self._apply_editor_to_segment(self._segments[self._selected_seg_idx]):
            self._refresh_table()

    def _approve_and_next(self) -> None:
        if self._selected_seg_idx is None:
            return
        idx = self._selected_seg_idx
        seg = self._segments[idx]
        if not self._apply_editor_to_segment(seg):
            return
        seg.status = ReviewStatus.APPROVED
        seg.reasons = []
        self._refresh_table()

        if not self._row_to_seg_idx:
            self._selected_seg_idx = None
            self._update_approve_buttons()
            return
        next_row = 0
        if idx in self._row_to_seg_idx:
            pos = self._row_to_seg_idx.index(idx)
            next_row = min(len(self._row_to_seg_idx) - 1, pos + 1)
        self._table.selectRow(next_row)
        self._load_segment_into_editor(self._row_to_seg_idx[next_row])

    def _delete_current(self) -> None:
        if self._selected_seg_idx is None:
            return
        idx = self._selected_seg_idx
        if 0 <= idx < len(self._segments):
            del self._segments[idx]
        for i, seg in enumerate(self._segments, start=1):
            seg.index = i
        self._selected_seg_idx = None
        self._edit_start.clear()
        self._edit_end.clear()
        self._edit_text.clear()
        self._reason_label.setText("")
        self._thumb_label.clear()
        self._thumb_label.setText(self._t("thumb_placeholder"))
        self._refresh_table()

    def _approve_all_flagged(self) -> None:
        count = 0
        for seg in self._segments:
            if seg.status == ReviewStatus.NEEDS_REVIEW:
                seg.status = ReviewStatus.APPROVED
                seg.reasons = []
                count += 1
        self._refresh_table()
        if count > 0:
            QMessageBox.information(
                self,
                self._t("dlg_approved_title"),
                self._t("dlg_approved_msg", count=count),
            )

    def _jump_to_selected_frame(self) -> None:
        if self._selected_seg_idx is None or not self._video_path:
            return
        seg = self._segments[self._selected_seg_idx]
        self._switch_tab("extract")
        self._scrub_slider.setValue(seg.start_ms)
        self._show_preview_at(seg.start_ms)

    # ------------------------------------------------------------------ Export & Session
    def _warn_if_unreviewed(self) -> bool:
        pending = sum(1 for s in self._segments if s.status == ReviewStatus.NEEDS_REVIEW)
        if pending > 0:
            ans = QMessageBox.question(
                self,
                self._t("dlg_unreviewed_title"),
                self._t("dlg_unreviewed_msg", count=pending),
            )
            return ans == QMessageBox.StandardButton.Yes
        return True

    def _export_srt(self) -> None:
        if not self._segments:
            QMessageBox.information(
                self, self._t("dlg_nothing_export_title"), self._t("dlg_nothing_export_msg")
            )
            return
        if not self._warn_if_unreviewed():
            return
        default_name = (
            Path(self._video_path).stem + ".srt" if self._video_path else "subtitles.srt"
        )
        out, _ = QFileDialog.getSaveFileName(
            self, self._t("export_srt"), default_name, "SRT Subtitles (*.srt);;All files (*.*)"
        )
        if out:
            export_srt(self._segments, out)
            QMessageBox.information(
                self, self._t("dlg_exported_title"), self._t("dlg_exported_srt_msg", path=out)
            )

    def _export_txt(self) -> None:
        if not self._segments:
            QMessageBox.information(
                self, self._t("dlg_nothing_export_title"), self._t("dlg_nothing_export_msg")
            )
            return
        if not self._warn_if_unreviewed():
            return
        default_name = (
            Path(self._video_path).stem + ".txt" if self._video_path else "subtitles.txt"
        )
        out, _ = QFileDialog.getSaveFileName(
            self, self._t("export_txt"), default_name, "Text File (*.txt);;All files (*.*)"
        )
        if out:
            export_txt(
                self._segments, out, include_timestamps=self._txt_timestamps_cb.isChecked()
            )
            QMessageBox.information(
                self, self._t("dlg_exported_title"), self._t("dlg_exported_txt_msg", path=out)
            )

    def _save_session(self) -> None:
        if not self._segments and not self._video_path:
            QMessageBox.information(
                self, self._t("dlg_nothing_save_title"), self._t("dlg_nothing_save_msg")
            )
            return
        out, _ = QFileDialog.getSaveFileName(
            self,
            self._t("save_session"),
            "hardsub_session.json",
            "JSON Session (*.json);;All files (*.*)",
        )
        if out:
            save_session(
                out,
                video_path=self._video_path,
                config=self._build_config(),
                segments=self._segments,
            )
            QMessageBox.information(
                self,
                self._t("dlg_saved_session_title"),
                self._t("dlg_saved_session_msg", path=out),
            )

    def _load_session(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, self._t("load_session"), "", "JSON Session (*.json);;All files (*.*)"
        )
        if not path:
            return
        try:
            video_path, config, segments = load_session(path)
        except Exception as exc:
            QMessageBox.critical(self, self._t("dlg_load_error"), str(exc))
            return
        if video_path and os.path.exists(video_path):
            self._load_video_path(video_path)
        self._roi_canvas.set_roi(config.roi)
        # Drop legacy ignored entries and collapse legacy VERIFIED -> APPROVED
        cleaned: list[SubtitleSegment] = []
        for s in segments:
            if s.status == ReviewStatus.IGNORED:
                continue
            s.status = _normalize_status(s.status)
            cleaned.append(s)
        self._segments = cleaned
        self._refresh_table()
        self._switch_tab("review")

    def closeEvent(self, event) -> None:
        self._stop_event.set()
        if self._worker is not None and self._worker.isRunning():
            self._worker.wait(2000)
        event.accept()


def main() -> None:
    app = QApplication(sys.argv)
    base_font = QFont(_FONT_FAMILY, _scaled_size(12), QFont.Weight.Bold)
    app.setFont(base_font)
    win = HardSubApp()
    win.show()
    sys.exit(app.exec())
