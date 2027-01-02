"""PySide6 application matching the exact 3-screen Hardsub Extractor mockup.

Screens:
1. Extract subtitles (Video preview + Extraction setup)
2. Review subtitles (Subtitles table + Subtitle inspector + Export dropdown)
3. Settings popover (Appearance Dark/Light segmented pill + Interface language dropdown)
"""

from __future__ import annotations

import dataclasses
import json
import math
import os
import re
import sys
import threading
from pathlib import Path

import cv2
from PySide6.QtCore import QMimeData, QPoint, QPointF, QRectF, QSize, Qt, QThread, QTimer, Signal
from PySide6.QtGui import (
    QAction,
    QColor,
    QDrag,
    QFont,
    QIcon,
    QKeySequence,
    QPainter,
    QPen,
    QPixmap,
    QShortcut,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QComboBox,
    QDialog,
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
    QSpinBox,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QToolButton,
    QVBoxLayout,
    QWidget,
    QWidgetAction,
)

from ..exporters import (
    export_srt,
    export_txt,
    format_srt_timestamp,
    load_session_full,
    save_session,
)
from ..i18n import Translator
from ..models import (
    ExtractionConfig,
    ExtractionStats,
    ReviewStatus,
    ROIRect,
    ScriptMode,
    SrtExportMode,
    SubtitleSegment,
    TranslationProvider,
)
from ..native_bridge import clamp_ram_budget_mb, get_memory_stats
from ..ocr_engine import (
    EnhanceDiagnostics,
    RapidOCREngine,
    diagnose_enhance_decoding_full,
)
from ..pipeline import VideoInfo, extract_subtitles, inspect_video, read_frame_with_cap
from ..postprocess import merge_two_segments
from ..translator import (
    PROVIDER_SPECS,
    TranslationConfig,
    TranslationProgress,
    TranslationSummary,
    api_key_signature,
)
from .editor_tab import VideoEditorTab
from .roi_canvas import ROICanvas
from .translate_dialog import TranslateSettingsDialog, TranslateWorker

_FONT_FAMILY = "Arial"
_FONT_SCALE = 1.03


def _scaled_size(base_size: int) -> int:
    return int(math.ceil(base_size * _FONT_SCALE))


_THEMES = {
    "dark": {
        "bg": "#121214",
        "header": "#151517",
        "card": "#18181B",
        "inner": "#101012",
        "elev": "#222226",
        "elev_hover": "#2C2C31",
        "seg_track": "#151517",
        "seg_sel": "#242428",
        "border": "#28282D",
        "border_soft": "#202024",
        "text": "#EDEDEF",
        "text_2": "#A1A1AA",
        "muted": "#85858E",
        "accent": "#E09F3E",
        "accent_hover": "#E8AF58",
        "accent_fg": "#121214",
        "accent_text": "#E5AA4C",
        "primary_bg": "#EDEDEF",
        "primary_hover": "#FFFFFF",
        "primary_fg": "#121214",
        "disabled_bg": "#1E1E22",
        "disabled_fg": "#64646C",
        "badge_bg": "#222226",
        "badge_fg": "#A1A1AA",
        "badge_active_bg": "#323238",
        "badge_active_fg": "#EDEDEF",
        "amber_bg": "#261D0D",
        "amber_fg": "#E5AA4C",
        "green_bg": "#12261C",
        "green_border": "#21543A",
        "green_fg": "#4CC38A",
        "green_btn": "#16804B",
        "green_btn_hover": "#1B9859",
        "red_bg": "#281415",
        "red_border": "#5E2326",
        "red_fg": "#F48F92",
        "red_fill": "#E5484D",
        "red_hover": "#DC3E42",
        "sel_bg": "#26262B",
        "sel_fg": "#EDEDEF",
        "slider_track": "#2B2B31",
        "slider_fill": "#E09F3E",
        "thumb_bg": "#EDEDEF",
    },
    "light": {
        "bg": "#F7F7F8",
        "header": "#FFFFFF",
        "card": "#FFFFFF",
        "inner": "#F2F2F4",
        "elev": "#F2F2F4",
        "elev_hover": "#E6E6EA",
        "seg_track": "#EFEFF1",
        "seg_sel": "#FFFFFF",
        "border": "#E2E2E6",
        "border_soft": "#ECECEF",
        "text": "#17171A",
        "text_2": "#52525B",
        "muted": "#6E6E77",
        "accent": "#B45309",
        "accent_hover": "#92400E",
        "accent_fg": "#FFFFFF",
        "accent_text": "#9A4A0B",
        "primary_bg": "#17171A",
        "primary_hover": "#27272C",
        "primary_fg": "#FFFFFF",
        "disabled_bg": "#EFEFF1",
        "disabled_fg": "#9898A2",
        "badge_bg": "#E6E6EA",
        "badge_fg": "#52525B",
        "badge_active_bg": "#17171A",
        "badge_active_fg": "#FFFFFF",
        "amber_bg": "#FFFBEB",
        "amber_fg": "#92400E",
        "green_bg": "#ECFDF3",
        "green_border": "#BBF7D0",
        "green_fg": "#15803D",
        "green_btn": "#16A34A",
        "green_btn_hover": "#15803D",
        "red_bg": "#FEF2F2",
        "red_border": "#FECACA",
        "red_fg": "#B91C1C",
        "red_fill": "#DC2626",
        "red_hover": "#B91C1C",
        "sel_bg": "#E6E6EA",
        "sel_fg": "#17171A",
        "slider_track": "#D8D8DF",
        "slider_fill": "#B45309",
        "thumb_bg": "#17171A",
    },
}


def _icon_cache_dir(theme_name: str) -> Path:
    """Return local icon cache directory (inside repo/exe folder, never C:)."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent / ".hardsub_cache" / "icons" / theme_name
    return Path(__file__).resolve().parents[3] / ".hardsub_cache" / "icons" / theme_name


def _ensure_chevron_icons(theme_name: str) -> tuple[str, str]:
    """Render crisp up/down chevron PNGs for QSpinBox and QComboBox stylesheets."""
    p = _THEMES[theme_name]
    icon_dir = _icon_cache_dir(theme_name)
    icon_dir.mkdir(parents=True, exist_ok=True)
    specs = {
        "up": [(2.0, 6.5), (5.0, 3.2), (8.0, 6.5)],
        "down": [(2.0, 3.5), (5.0, 6.8), (8.0, 3.5)],
    }
    urls: dict[str, str] = {}
    for name, pts in specs.items():
        fp = icon_dir / f"chev_{name}.png"
        pm = QPixmap(10, 10)
        pm.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pm)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        pen = QPen(QColor(p["text_2"]), 1.5)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)
        painter.drawPolyline([QPointF(x, y) for x, y in pts])
        painter.end()
        pm.save(str(fp), "PNG")
        urls[name] = str(fp).replace("\\", "/")
    return urls["up"], urls["down"]


def _build_stylesheet(theme_name: str) -> str:
    p = _THEMES[theme_name]
    chev_up_url, chev_down_url = _ensure_chevron_icons(theme_name)
    return f"""
QWidget {{
    background-color: {p['bg']};
    color: {p['text']};
    font-family: "Segoe UI", "Inter", "IBM Plex Sans", "Noto Sans CJK SC", "Noto Sans CJK TC", sans-serif;
    font-size: {_scaled_size(12)}px;
    font-weight: 400;
}}
QFrame#HeaderBar {{
    background-color: {p['header']};
    border: none;
    border-bottom: 1px solid {p['border']};
}}
QFrame#FooterBar {{
    background-color: {p['header']};
    border: none;
    border-top: 1px solid {p['border']};
}}
QFrame#Card {{
    background-color: {p['card']};
    border: 1px solid {p['border']};
    border-radius: 12px;
}}
QFrame#CardHeaderDivider {{
    background-color: {p['border_soft']};
    border: none;
}}
QWidget#TransparentPane {{
    background: transparent;
}}
QFrame#PreviewStage {{
    background-color: {p['inner']};
    border: 1px solid {p['border_soft']};
    border-radius: 8px;
}}
QFrame#SegTrack {{
    background-color: {p['seg_track']};
    border: 1px solid {p['border']};
    border-radius: 10px;
}}
QFrame#IconBadge {{
    background-color: {p['elev']};
    border: 1px solid {p['border']};
    border-radius: 8px;
}}
QFrame#ValueBox {{
    background-color: {p['inner']};
    border: 1px solid {p['border']};
    border-radius: 6px;
}}
QFrame#PopoverCard {{
    background-color: {p['card']};
    border: 1px solid {p['border']};
    border-radius: 12px;
}}
QLabel {{
    background: transparent;
    border: none;
}}
QLabel#Brand {{
    color: {p['text']};
    font-size: {_scaled_size(14)}px;
    font-weight: 600;
}}
QLabel#PageTitle {{
    color: {p['text']};
    font-size: {_scaled_size(24)}px;
    font-weight: 600;
}}
QLabel#PageSubtitle {{
    color: {p['text_2']};
    font-size: {_scaled_size(12)}px;
    font-weight: 400;
}}
QLabel#CardTitle {{
    color: {p['text']};
    font-size: {_scaled_size(13)}px;
    font-weight: 600;
}}
QLabel#SectionHeader {{
    color: {p['text_2']};
    font-size: {_scaled_size(12)}px;
    font-weight: 500;
}}
QLabel#Muted {{
    color: {p['muted']};
    font-size: {_scaled_size(11)}px;
    font-weight: 400;
}}
QLabel#MutedBold {{
    color: {p['text_2']};
    font-size: {_scaled_size(12)}px;
    font-weight: 500;
}}
QLabel#MonoReadout {{
    color: {p['text']};
    font-family: "Consolas", "Cascadia Mono", monospace;
    font-size: {_scaled_size(12)}px;
    font-weight: 500;
}}
QLabel#EmptyTitle {{
    color: {p['text']};
    font-size: {_scaled_size(14)}px;
    font-weight: 600;
}}
QLabel#StepBadge {{
    background-color: {p['badge_bg']};
    color: {p['badge_fg']};
    border: 1px solid {p['border']};
    border-radius: 6px;
    font-family: "Consolas", "Cascadia Mono", monospace;
    font-size: {_scaled_size(11)}px;
    font-weight: 600;
}}
QLabel#ThumbBox {{
    background-color: {p['inner']};
    border: 1px solid {p['border']};
    border-radius: 8px;
    color: {p['muted']};
}}
QLabel#DotIndicator {{
    color: {p['muted']};
    font-size: {_scaled_size(11)}px;
    font-weight: 400;
}}
QPushButton, QToolButton {{
    background-color: {p['elev']};
    color: {p['text']};
    border: 1px solid {p['border']};
    border-radius: 8px;
    padding: 5px 12px;
    min-height: 20px;
    font-size: {_scaled_size(12)}px;
    font-weight: 500;
}}
QPushButton:hover, QToolButton:hover {{
    background-color: {p['elev_hover']};
}}
QPushButton:disabled, QToolButton:disabled {{
    background-color: {p['disabled_bg']};
    color: {p['disabled_fg']};
    border-color: {p['border_soft']};
}}
QPushButton#Primary {{
    background-color: {p['primary_bg']};
    color: {p['primary_fg']};
    border: none;
    border-radius: 8px;
    padding: 6px 16px;
    font-weight: 600;
}}
QPushButton#Primary:hover {{
    background-color: {p['primary_hover']};
}}
QPushButton#Primary:disabled {{
    background-color: {p['disabled_bg']};
    color: {p['disabled_fg']};
    border: none;
}}
QPushButton#ApproveBtn {{
    background-color: {p['green_btn']};
    color: #ffffff;
    border: none;
    border-radius: 8px;
    padding: 6px 14px;
    font-weight: 500;
}}
QPushButton#ApproveBtn:hover {{
    background-color: {p['green_btn_hover']};
}}
QPushButton#ApproveBtn:disabled {{
    background-color: {p['disabled_bg']};
    color: {p['disabled_fg']};
    border: none;
}}
QPushButton#Danger {{
    background-color: {p['red_fill']};
    color: #ffffff;
    border: none;
    border-radius: 8px;
    padding: 6px 14px;
    font-weight: 500;
}}
QPushButton#Danger:hover {{
    background-color: {p['red_hover']};
}}
QPushButton#SegBtn {{
    background-color: transparent;
    color: {p['text_2']};
    border: none;
    border-radius: 6px;
    padding: 5px 14px;
    font-weight: 400;
}}
QPushButton#SegBtn:hover {{
    color: {p['text']};
    background-color: {p['elev']};
}}
QPushButton#SegBtnActive {{
    background-color: {p['seg_sel']};
    color: {p['text']};
    border: 1px solid {p['border']};
    border-radius: 6px;
    padding: 5px 14px;
    font-weight: 500;
}}
QPushButton#GhostBtn {{
    background-color: transparent;
    color: {p['text_2']};
    border: 1px solid {p['border']};
    border-radius: 6px;
    padding: 4px 10px;
    font-weight: 400;
}}
QPushButton#GhostBtn:hover {{
    color: {p['text']};
    background-color: {p['elev']};
}}
QToolButton::menu-indicator {{
    image: none;
    width: 0px;
}}
QToolButton#IconBtn {{
    padding: 0px;
}}
QMenu {{
    background-color: {p['card']};
    color: {p['text']};
    border: 1px solid {p['border']};
    border-radius: 10px;
    padding: 6px;
}}
QMenu::item {{
    padding: 6px 18px 6px 12px;
    border-radius: 6px;
    font-weight: 400;
}}
QMenu::item:selected {{
    background-color: {p['elev_hover']};
    color: {p['text']};
}}
QMenu::separator {{
    height: 1px;
    background: {p['border']};
    margin: 5px 6px;
}}
QComboBox {{
    background-color: {p['inner']};
    color: {p['text']};
    border: 1px solid {p['border']};
    border-radius: 8px;
    padding: 5px 10px;
    min-height: 20px;
    font-weight: 400;
}}
QComboBox:focus {{
    border-color: {p['accent']};
}}
QComboBox::drop-down {{
    border: none;
    width: 24px;
}}
QComboBox::down-arrow {{
    image: url("{chev_down_url}");
    width: 10px;
    height: 10px;
}}
QComboBox QAbstractItemView {{
    background-color: {p['card']};
    color: {p['text']};
    border: 1px solid {p['border']};
    selection-background-color: {p['elev_hover']};
    selection-color: {p['text']};
    outline: none;
    padding: 4px;
}}
QComboBox QAbstractItemView::item {{
    background-color: {p['card']};
    color: {p['text']};
    padding: 6px 10px;
    min-height: 22px;
}}
QComboBox QAbstractItemView::item:selected,
QComboBox QAbstractItemView::item:hover {{
    background-color: {p['elev_hover']};
    color: {p['text']};
}}
QLineEdit, QTextEdit {{
    background-color: {p['inner']};
    color: {p['text']};
    border: 1px solid {p['border']};
    border-radius: 8px;
    padding: 5px 8px;
    font-weight: 400;
    selection-background-color: {p['sel_bg']};
    selection-color: {p['sel_fg']};
}}
QSpinBox, QDoubleSpinBox {{
    background-color: {p['inner']};
    color: {p['text']};
    border: 1px solid {p['border']};
    border-radius: 8px;
    padding: 4px 24px 4px 10px;
    min-height: 20px;
    font-family: "Consolas", "Cascadia Mono", monospace;
    font-weight: 400;
    selection-background-color: {p['sel_bg']};
    selection-color: {p['sel_fg']};
}}
QSpinBox::up-button, QDoubleSpinBox::up-button,
QSpinBox::down-button, QDoubleSpinBox::down-button {{
    subcontrol-origin: border;
    width: 20px;
    border-left: 1px solid {p['border']};
    background-color: {p['elev']};
}}
QSpinBox::up-button, QDoubleSpinBox::up-button {{
    subcontrol-position: top right;
    border-top-right-radius: 7px;
    border-bottom: 1px solid {p['border_soft']};
}}
QSpinBox::down-button, QDoubleSpinBox::down-button {{
    subcontrol-position: bottom right;
    border-bottom-right-radius: 7px;
}}
QSpinBox::up-button:hover, QDoubleSpinBox::up-button:hover,
QSpinBox::down-button:hover, QDoubleSpinBox::down-button:hover {{
    background-color: {p['elev_hover']};
}}
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {{
    image: url("{chev_up_url}");
    width: 10px;
    height: 10px;
}}
QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {{
    image: url("{chev_down_url}");
    width: 10px;
    height: 10px;
}}
QLineEdit:focus, QTextEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus {{
    border-color: {p['accent']};
}}
QLineEdit#MonoReadout {{
    font-family: "Consolas", "Cascadia Mono", monospace;
    font-size: {_scaled_size(12)}px;
}}
QTextEdit {{
    font-family: "Noto Sans CJK SC", "Noto Sans CJK TC", "Segoe UI", sans-serif;
    font-size: {_scaled_size(14)}px;
}}
QTableWidget {{
    background-color: {p['card']};
    alternate-background-color: {p['inner']};
    gridline-color: {p['border_soft']};
    border: none;
    font-family: "Noto Sans CJK SC", "Noto Sans CJK TC", "Segoe UI", sans-serif;
    font-size: {_scaled_size(12)}px;
    font-weight: 400;
    selection-background-color: {p['sel_bg']};
    selection-color: {p['sel_fg']};
}}
QListWidget {{
    background-color: {p['inner']};
    color: {p['text']};
    border: 1px solid {p['border']};
    border-radius: 8px;
    padding: 4px;
    outline: none;
}}
QListWidget::item {{
    padding: 6px 8px;
    border-radius: 6px;
}}
QListWidget::item:selected {{
    background-color: {p['sel_bg']};
    color: {p['sel_fg']};
}}
QHeaderView::section {{
    background-color: {p['card']};
    color: {p['muted']};
    border: none;
    border-bottom: 1px solid {p['border']};
    padding: 8px 8px;
    font-size: {_scaled_size(11)}px;
    font-weight: 500;
}}
QSlider {{
    background: transparent;
    border: none;
}}
QSlider::groove:horizontal {{
    height: 4px;
    background: {p['slider_track']};
    border-radius: 2px;
}}
QSlider::sub-page:horizontal {{
    background: {p['slider_fill']};
    border-radius: 2px;
}}
QSlider::handle:horizontal {{
    background: {p['thumb_bg']};
    border: 1px solid {p['border']};
    width: 12px;
    height: 12px;
    margin: -4px 0;
    border-radius: 6px;
}}
QProgressBar {{
    background-color: {p['slider_track']};
    border: none;
    border-radius: 4px;
    height: 6px;
}}
QProgressBar::chunk {{
    background-color: {p['accent']};
    border-radius: 4px;
}}
"""


_SRT_TIME_RE = re.compile(r"^(\d+):(\d{2}):(\d{2})[,.](\d{1,3})$")


def _sensitivity_to_threshold(sensitivity: int) -> float:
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
    return ReviewStatus.APPROVED if status == ReviewStatus.VERIFIED else status


def _make_vector_icon(kind: str, color_hex: str, size: int = 18) -> QIcon:
    """Draw minimal crisp monochrome icons matching the mockup."""
    pix = QPixmap(size, size)
    pix.fill(Qt.GlobalColor.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    c = QColor(color_hex)
    pen = QPen(c, 1.5)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    p.setPen(pen)
    p.setBrush(Qt.BrushStyle.NoBrush)

    if kind == "video":
        p.drawRoundedRect(QRectF(2.5, 4.0, size - 5.0, size - 8.0), 2.5, 2.5)
        cx, cy = size / 2.0, size / 2.0
        p.drawPolygon([QPointF(cx - 2.0, cy - 2.8), QPointF(cx + 3.0, cy), QPointF(cx - 2.0, cy + 2.8)])
    elif kind == "subtitles":
        p.drawRoundedRect(QRectF(2.5, 4.0, size - 5.0, size - 8.0), 2.5, 2.5)
        p.drawLine(QPointF(5.5, size * 0.56), QPointF(size - 5.5, size * 0.56))
        p.drawLine(QPointF(5.5, size * 0.72), QPointF(size - 8.0, size * 0.72))
    elif kind == "search":
        p.drawEllipse(QPointF(size * 0.44, size * 0.44), size * 0.25, size * 0.25)
        p.drawLine(QPointF(size * 0.62, size * 0.62), QPointF(size - 3.0, size - 3.0))
    elif kind == "play":
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPolygon([QPointF(5.0, 3.5), QPointF(size - 4.0, size / 2.0), QPointF(5.0, size - 3.5)])
    elif kind == "export":
        mid = size / 2.0
        p.drawLine(QPointF(mid, 3.0), QPointF(mid, size - 6.5))
        p.drawLine(QPointF(mid - 3.5, size - 9.5), QPointF(mid, size - 6.0))
        p.drawLine(QPointF(mid + 3.5, size - 9.5), QPointF(mid, size - 6.0))
        p.drawLine(QPointF(3.5, size - 3.5), QPointF(size - 3.5, size - 3.5))
    elif kind == "folder":
        p.drawPolygon(
            [
                QPointF(2.5, 4.5),
                QPointF(6.2, 4.5),
                QPointF(7.6, 6.2),
                QPointF(size - 2.5, 6.2),
                QPointF(size - 2.5, size - 3.5),
                QPointF(2.5, size - 3.5),
            ]
        )
    elif kind == "settings":
        import math as _math

        cx, cy = size / 2.0, size / 2.0
        r_outer = size * 0.44
        r_inner = size * 0.31
        for i in range(8):
            ang = i * (_math.pi / 4.0)
            p.drawLine(
                QPointF(cx + r_inner * _math.cos(ang), cy + r_inner * _math.sin(ang)),
                QPointF(cx + r_outer * _math.cos(ang), cy + r_outer * _math.sin(ang)),
            )
        p.drawEllipse(QPointF(cx, cy), r_inner, r_inner)
        p.drawEllipse(QPointF(cx, cy), size * 0.12, size * 0.12)
    elif kind == "reset":
        p.drawLine(QPointF(3.0, 6.0), QPointF(3.0, 3.0))
        p.drawLine(QPointF(3.0, 3.0), QPointF(6.0, 3.0))
        p.drawLine(QPointF(size - 6.0, 3.0), QPointF(size - 3.0, 3.0))
        p.drawLine(QPointF(size - 3.0, 3.0), QPointF(size - 3.0, 6.0))
        p.drawLine(QPointF(3.0, size - 6.0), QPointF(3.0, size - 3.0))
        p.drawLine(QPointF(3.0, size - 3.0), QPointF(6.0, size - 3.0))
        p.drawLine(QPointF(size - 6.0, size - 3.0), QPointF(size - 3.0, size - 3.0))
        p.drawLine(QPointF(size - 3.0, size - 3.0), QPointF(size - 3.0, size - 6.0))
    p.end()
    return QIcon(pix)


def _divider() -> QFrame:
    d = QFrame()
    d.setObjectName("CardHeaderDivider")
    d.setFixedHeight(1)
    return d


class _SpinnerWidget(QWidget):
    """Compact rotating ring spinner shown while checking Enhance Decoding."""

    def __init__(self, size: int = 16, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedSize(size, size)
        self._angle = 0
        self._timer = QTimer(self)
        self._timer.setInterval(30)
        self._timer.timeout.connect(self._tick)

    def start(self) -> None:
        self.setVisible(True)
        self._timer.start()

    def stop(self) -> None:
        self._timer.stop()
        self.setVisible(False)

    def _tick(self) -> None:
        self._angle = (self._angle + 24) % 360
        self.update()

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        pen = QPen(QColor("#e4e4e7"), 2.2)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        p.setPen(pen)
        rect = QRectF(2.5, 2.5, self.width() - 5.0, self.height() - 5.0)
        p.drawArc(rect, -self._angle * 16, 250 * 16)
        p.end()


class _EnhanceCheckWorker(QThread):
    result = Signal(object)

    def run(self) -> None:
        diag = diagnose_enhance_decoding_full()
        self.result.emit(diag)


class _CornerToast(QFrame):
    """Dismissible notification banner anchored to the bottom-left corner."""

    def __init__(self, parent: QWidget, theme_name: str = "dark") -> None:
        super().__init__(parent)
        self._theme_name = theme_name
        self._last_success = False
        hl = QHBoxLayout(self)
        hl.setContentsMargins(12, 8, 8, 8)
        hl.setSpacing(8)
        self._lbl = QLabel()
        self._lbl.setWordWrap(True)
        self._lbl.setMaximumWidth(360)
        hl.addWidget(self._lbl, 1)
        close_btn = QPushButton("×")
        close_btn.clicked.connect(self.hide)
        hl.addWidget(close_btn, 0, Qt.AlignmentFlag.AlignTop)

        self._apply_toast_style(success=False)
        self._hide_timer = QTimer(self)
        self._hide_timer.setSingleShot(True)
        self._hide_timer.timeout.connect(self.hide)
        self.hide()

    def set_theme(self, theme_name: str) -> None:
        self._theme_name = theme_name
        self._apply_toast_style(success=self._last_success)

    def _apply_toast_style(self, *, success: bool) -> None:
        self._last_success = success
        p = _THEMES.get(self._theme_name, _THEMES["dark"])
        if success:
            bg, border, fg = p["green_bg"], p["green_border"], p["green_fg"]
        else:
            bg, border, fg = p["red_bg"], p["red_border"], p["red_fg"]
        self.setStyleSheet(
            f"QFrame {{ background-color: {bg}; border: 1px solid {border}; border-radius: 8px; }}"
            f"QLabel {{ color: {fg}; background: transparent; border: none; font-weight: 500; }}"
            f"QPushButton {{ background: transparent; color: {fg}; border: none; padding: 2px 6px; font-weight: 500; }}"
            f"QPushButton:hover {{ color: {p['text']}; }}"
        )

    def show_success(self, message: str, duration_ms: int = 5000) -> None:
        self._apply_toast_style(success=True)
        self._lbl.setText(message)
        self.adjustSize()
        self.reposition()
        self.show()
        self.raise_()
        self._hide_timer.start(duration_ms)

    def show_error(self, message: str, duration_ms: int = 7000) -> None:
        self._apply_toast_style(success=False)
        self._lbl.setText(message)
        self.adjustSize()
        self.reposition()
        self.show()
        self.raise_()
        self._hide_timer.start(duration_ms)

    def reposition(self) -> None:
        p = self.parentWidget()
        if p is None:
            return
        self.move(24, max(20, p.height() - self.height() - 48))


_SEG_MIME = "application/x-hardsub-segment-row"


class _SubtitleTableWidget(QTableWidget):
    """QTableWidget supporting drag-and-drop row merging (drop source row onto target row)."""

    rowMergeRequested = Signal(int, int)

    def __init__(self, rows: int, cols: int, parent: QWidget | None = None) -> None:
        super().__init__(rows, cols, parent)
        self._drag_source_row: int = -1
        self._drop_target_row: int = -1
        self._is_dark: bool = True

        self.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.setDragEnabled(True)
        self.setAcceptDrops(True)
        self.setDropIndicatorShown(False)
        self.setDragDropMode(QAbstractItemView.DragDropMode.DragDrop)
        self.setDefaultDropAction(Qt.DropAction.MoveAction)
        self.setAutoScroll(True)

    def set_theme(self, is_dark: bool) -> None:
        self._is_dark = bool(is_dark)
        self.viewport().update()

    @staticmethod
    def _parse_source_row(mime: QMimeData | None) -> int | None:
        if mime is None or not mime.hasFormat(_SEG_MIME):
            return None
        try:
            return int(bytes(mime.data(_SEG_MIME)).decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            return None

    def _build_drag_pixmap(self, row: int) -> QPixmap:
        idx_text = self.item(row, 0).text() if self.item(row, 0) else str(row + 1)
        start_text = self.item(row, 1).text() if self.item(row, 1) else ""
        sub_text = self.item(row, 5).text() if self.item(row, 5) else ""
        if len(sub_text) > 22:
            sub_text = sub_text[:21] + "…"
        label = f"#{idx_text}  {start_text}  {sub_text}".strip()

        w, h = 290, 30
        pm = QPixmap(w, h)
        pm.fill(Qt.GlobalColor.transparent)
        p = QPainter(pm)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        bg = QColor(30, 30, 34, 235) if self._is_dark else QColor(255, 255, 255, 240)
        border = QColor("#22c55e")
        fg = QColor("#f4f4f5") if self._is_dark else QColor("#09090b")
        p.setBrush(bg)
        p.setPen(QPen(border, 1.5))
        p.drawRoundedRect(QRectF(1, 1, w - 2, h - 2), 6, 6)
        p.setPen(fg)
        p.setFont(QFont(_FONT_FAMILY, _scaled_size(11), QFont.Weight.Bold))
        p.drawText(QRectF(10, 0, w - 20, h), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, label)
        p.end()
        return pm

    def startDrag(self, _supportedActions) -> None:
        sel = self.selectionModel()
        rows = sel.selectedRows() if sel is not None else []
        if not rows:
            return
        source_row = rows[0].row()
        if not (0 <= source_row < self.rowCount()):
            return
        self._drag_source_row = source_row
        self._drop_target_row = -1
        self.viewport().update()

        mime = QMimeData()
        mime.setData(_SEG_MIME, str(source_row).encode("utf-8"))
        drag = QDrag(self)
        drag.setMimeData(mime)
        pm = self._build_drag_pixmap(source_row)
        drag.setPixmap(pm)
        drag.setHotSpot(QPoint(18, pm.height() // 2))
        try:
            drag.exec(Qt.DropAction.MoveAction)
        finally:
            self._drag_source_row = -1
            self._drop_target_row = -1
            self.viewport().update()

    def dragEnterEvent(self, event) -> None:
        if event.source() is self and self._parse_source_row(event.mimeData()) is not None:
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragMoveEvent(self, event) -> None:
        src = self._parse_source_row(event.mimeData())
        if event.source() is not self or src is None:
            self._set_drop_target(-1)
            event.ignore()
            return
        target = self.indexAt(event.position().toPoint()).row()
        if 0 <= target < self.rowCount() and target != src:
            self._set_drop_target(target)
            event.acceptProposedAction()
        else:
            self._set_drop_target(-1)
            event.ignore()

    def dragLeaveEvent(self, event) -> None:
        self._set_drop_target(-1)
        event.accept()

    def dropEvent(self, event) -> None:
        src = self._parse_source_row(event.mimeData())
        target = self.indexAt(event.position().toPoint()).row()
        self._drag_source_row = -1
        self._set_drop_target(-1)
        if (
            event.source() is self
            and src is not None
            and 0 <= src < self.rowCount()
            and 0 <= target < self.rowCount()
            and target != src
        ):
            event.acceptProposedAction()
            self.rowMergeRequested.emit(src, target)
        else:
            event.ignore()

    def _set_drop_target(self, row: int) -> None:
        if row != self._drop_target_row:
            self._drop_target_row = row
            self.viewport().update()

    def _row_visual_rect(self, row: int) -> QRectF | None:
        if not (0 <= row < self.rowCount()) or self.columnCount() <= 0:
            return None
        left_r = self.visualRect(self.model().index(row, 0))
        right_r = self.visualRect(self.model().index(row, self.columnCount() - 1))
        if not left_r.isValid() or not right_r.isValid():
            return None
        return QRectF(left_r.united(right_r)).adjusted(2.0, 1.0, -2.0, -1.0)

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        target_rect = self._row_visual_rect(self._drop_target_row)
        source_rect = (
            self._row_visual_rect(self._drag_source_row)
            if self._drag_source_row >= 0 and self._drop_target_row >= 0
            else None
        )
        if target_rect is None and source_rect is None:
            return
        p = QPainter(self.viewport())
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        if source_rect is not None:
            dash_pen = QPen(QColor(161, 161, 170, 130), 1.2, Qt.PenStyle.DashLine)
            p.setPen(dash_pen)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRoundedRect(source_rect, 4, 4)
        if target_rect is not None:
            fill = QColor(34, 197, 94, 44) if self._is_dark else QColor(22, 163, 74, 34)
            border = QColor("#22c55e") if self._is_dark else QColor("#16a34a")
            p.fillRect(target_rect, fill)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(border, 2.0))
            p.drawRoundedRect(target_rect, 4, 4)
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
        *,
        ocr_engine: RapidOCREngine | None = None,
        use_gpu_det: bool = True,
        use_gpu_rec: bool = True,
    ) -> None:
        super().__init__()
        self._video_path = video_path
        self._config = config
        self._stop_event = stop_event
        self._pause_event = pause_event
        self._ocr_engine = ocr_engine
        self._use_gpu_det = use_gpu_det
        self._use_gpu_rec = use_gpu_rec

    def run(self) -> None:
        try:
            checkpoint_path = Path.cwd() / ".hardsub_cache" / "autosave_session.json"
            ocr_engine = self._ocr_engine or RapidOCREngine(
                script_mode=self._config.script_mode,
                custom_rec_model_path=self._config.custom_rec_model_path,
                custom_rec_keys_path=self._config.custom_rec_keys_path,
                enhance_decoding=self._config.enhance_decoding,
                use_gpu_det=self._use_gpu_det,
                use_gpu_rec=self._use_gpu_rec,
            )
            segments, stats = extract_subtitles(
                self._video_path,
                self._config,
                ocr_engine=ocr_engine,
                progress_cb=lambda s: self.progress.emit(dataclasses.replace(s)),
                stop_event=self._stop_event,
                pause_event=self._pause_event,
                checkpoint_path=checkpoint_path,
            )
            self.finished_ok.emit(segments, stats)
        except Exception as exc:
            self.failed.emit(str(exc))


class HardSubApp(QMainWindow):
    """Exact 3-screen Hardsub Extractor UI (Extract, Review, Settings popover)."""

    def __init__(self) -> None:
        super().__init__()
        self._i18n = Translator("en")
        self._theme = "dark"
        self._active_tab = "extract"
        self._filter_mode = "all"
        self._txt_include_ts = False
        self._enhance_decoding = False
        self._ocr_use_gpu_det = True
        self._ocr_use_gpu_rec = True
        self._enhance_check_quiet = False
        self._enhance_last_label = ""
        self._enhance_last_detail = ""
        self._optimize_mode = False
        self._optimize_profile = "balanced"
        self._accuracy_mode = "balanced"
        self._script_mode = ScriptMode.AUTO
        self._editor_max_undo = 20
        mem_info = get_memory_stats(0)
        self._total_phys_ram_mb = mem_info.total_phys_mb
        self._max_ram_cap_mb = mem_info.max_allowed_cap_mb
        self._max_ram_mb = mem_info.budget_mb
        self._cached_ocr_engine: RapidOCREngine | None = None
        self._cached_ocr_key: tuple | None = None
        self._is_paused = False
        self._last_done_stats: ExtractionStats | None = None

        self._video_path = ""
        self._video_info: VideoInfo | None = None
        self._preview_cap: cv2.VideoCapture | None = None
        self._preview_cap_path: str = ""
        self._scrub_pending_ms: int | None = None
        self._scrub_timer = QTimer(self)
        self._scrub_timer.setSingleShot(True)
        self._scrub_timer.setInterval(20)
        self._scrub_timer.timeout.connect(self._flush_stage1_scrub)
        self._segments: list[SubtitleSegment] = []
        self._row_to_seg_idx: list[int] = []
        self._selected_seg_idx: int | None = None
        self._merge_undo_stack: list[tuple[list[SubtitleSegment], int | None]] = []

        # Translate tab state (API settings scoped solely to Screen 3)
        self._tr_provider: TranslationProvider = TranslationProvider.GEMINI
        self._tr_models: dict[str, str] = {
            p.value: spec.default_model for p, spec in PROVIDER_SPECS.items()
        }
        self._tr_keys: dict[str, str] = {}
        self._tr_verified_sigs: dict[str, str] = {}
        self._tr_available_models: dict[str, list[str]] = {}
        self._tr_row_to_seg_idx: list[int] = []
        self._tr_selected_seg_idx: int | None = None
        self._tr_worker: TranslateWorker | None = None
        self._tr_stop_event = threading.Event()

        self._worker: _ExtractWorker | None = None
        self._enhance_worker: _EnhanceCheckWorker | None = None
        self._stop_event = threading.Event()
        self._pause_event = threading.Event()

        self.resize(1280, 780)
        self.setMinimumSize(1020, 660)

        self._build_ui()
        self._toast = _CornerToast(self)
        self._apply_theme()
        self._apply_translations()
        self._switch_tab("extract")
        self._update_approve_buttons()
        self._load_local_settings()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if hasattr(self, "_toast") and self._toast.isVisible():
            self._toast.reposition()

    def _t(self, key: str, **kwargs) -> str:
        return self._i18n.t(key, **kwargs)

    # ------------------------------------------------------------------ Shell
    def _build_ui(self) -> None:
        root = QWidget()
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        outer.addWidget(self._build_header())

        self._stack = QStackedWidget()
        self._stack.addWidget(self._build_extract_view())
        self._stack.addWidget(self._build_review_view())
        self._stack.addWidget(self._build_translate_view())
        self._editor_tab = VideoEditorTab(
            t_fn=self._t,
            theme_tokens=_THEMES[self._theme],
            on_toast=self._on_translate_toast,
            max_undo=self._editor_max_undo,
            parent=self,
        )
        self._stack.addWidget(self._editor_tab)
        outer.addWidget(self._stack, 1)

        outer.addWidget(self._build_footer())

    def _build_header(self) -> QFrame:
        bar = QFrame()
        bar.setObjectName("HeaderBar")
        bar.setFixedHeight(56)
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(24, 8, 24, 8)
        layout.setSpacing(8)

        # Left wordmark
        self._brand_lbl = QLabel()
        self._brand_lbl.setObjectName("Brand")
        layout.addWidget(self._brand_lbl)
        layout.addStretch(1)

        # Centered segmented pill: (1) Extract | (2) Review | (3) Translate | (4) Edit & Export
        seg_track = QFrame()
        seg_track.setObjectName("SegTrack")
        st_l = QHBoxLayout(seg_track)
        st_l.setContentsMargins(4, 4, 4, 4)
        st_l.setSpacing(4)

        self._nav_extract_btn = QPushButton()
        self._nav_extract_btn.setObjectName("SegBtnActive")
        self._nav_extract_btn.clicked.connect(lambda: self._switch_tab("extract"))
        st_l.addWidget(self._nav_extract_btn)

        self._nav_review_btn = QPushButton()
        self._nav_review_btn.setObjectName("SegBtn")
        self._nav_review_btn.clicked.connect(lambda: self._switch_tab("review"))
        st_l.addWidget(self._nav_review_btn)

        self._nav_translate_btn = QPushButton()
        self._nav_translate_btn.setObjectName("SegBtn")
        self._nav_translate_btn.clicked.connect(lambda: self._switch_tab("translate"))
        st_l.addWidget(self._nav_translate_btn)

        self._nav_editor_btn = QPushButton()
        self._nav_editor_btn.setObjectName("SegBtn")
        self._nav_editor_btn.clicked.connect(lambda: self._switch_tab("editor"))
        st_l.addWidget(self._nav_editor_btn)

        layout.addWidget(seg_track)
        layout.addStretch(1)

        # Right: Session (with folder icon) and Settings (icon only)
        self._btn_session = QToolButton()
        self._btn_session.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self._btn_session.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self._session_menu = QMenu(self)
        self._act_open_session = QAction(self._session_menu)
        self._act_open_session.triggered.connect(self._load_session)
        self._act_save_session = QAction(self._session_menu)
        self._act_save_session.triggered.connect(self._save_session)
        self._session_menu.addAction(self._act_open_session)
        self._session_menu.addAction(self._act_save_session)
        self._btn_session.setMenu(self._session_menu)
        layout.addWidget(self._btn_session)

        self._btn_settings = QToolButton()
        self._btn_settings.setObjectName("IconBtn")
        self._btn_settings.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self._btn_settings.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
        self._btn_settings.setFixedSize(34, 34)
        self._settings_menu = QMenu(self)
        self._build_settings_popover()
        self._btn_settings.setMenu(self._settings_menu)
        layout.addWidget(self._btn_settings)

        return bar

    def _build_settings_popover(self) -> None:
        """Minimal 380px grouped Settings popover: General + Extraction (tooltips for details)."""
        self._settings_menu.clear()
        card = QWidget()
        card.setFixedWidth(384)
        card.setObjectName("TransparentPane")
        cl = QVBoxLayout(card)
        cl.setContentsMargins(16, 16, 16, 16)
        cl.setSpacing(12)

        def _section_header(attr_name: str) -> QLabel:
            lbl = QLabel()
            lbl.setObjectName("SectionHeader")
            setattr(self, attr_name, lbl)
            return lbl

        # ── GENERAL ──
        cl.addWidget(_section_header("_sec_general_lbl"))

        app_row = QHBoxLayout()
        app_row.setSpacing(12)
        self._appearance_lbl = QLabel()
        app_row.addWidget(self._appearance_lbl)
        app_row.addStretch(1)
        app_track = QFrame()
        app_track.setObjectName("SegTrack")
        app_track.setFixedWidth(156)
        al = QHBoxLayout(app_track)
        al.setContentsMargins(3, 3, 3, 3)
        al.setSpacing(3)
        self._btn_theme_dark = QPushButton()
        self._btn_theme_dark.clicked.connect(lambda: self._set_theme("dark"))
        al.addWidget(self._btn_theme_dark, 1)
        self._btn_theme_light = QPushButton()
        self._btn_theme_light.clicked.connect(lambda: self._set_theme("light"))
        al.addWidget(self._btn_theme_light, 1)
        app_row.addWidget(app_track)
        cl.addLayout(app_row)

        lang_row = QHBoxLayout()
        lang_row.setSpacing(12)
        self._lang_title_lbl = QLabel()
        lang_row.addWidget(self._lang_title_lbl)
        lang_row.addStretch(1)
        self._lang_combo = QComboBox()
        self._lang_combo.setFixedWidth(156)
        self._populate_lang_combo()
        self._lang_combo.currentIndexChanged.connect(self._on_lang_combo_changed)
        lang_row.addWidget(self._lang_combo)
        self._style_lang_popup()
        cl.addLayout(lang_row)

        cl.addWidget(_divider())

        # ── EXTRACTION ──
        cl.addWidget(_section_header("_sec_extraction_lbl"))

        # Chinese Script (full-width 3-way pill)
        self._script_lbl = QLabel()
        cl.addWidget(self._script_lbl)
        script_track = QFrame()
        script_track.setObjectName("SegTrack")
        sl_h = QHBoxLayout(script_track)
        sl_h.setContentsMargins(3, 3, 3, 3)
        sl_h.setSpacing(3)
        self._btn_script_auto = QPushButton()
        self._btn_script_auto.clicked.connect(lambda: self._set_script_mode(ScriptMode.AUTO))
        sl_h.addWidget(self._btn_script_auto, 1)
        self._btn_script_simp = QPushButton()
        self._btn_script_simp.clicked.connect(lambda: self._set_script_mode(ScriptMode.SIMPLIFIED))
        sl_h.addWidget(self._btn_script_simp, 1)
        self._btn_script_trad = QPushButton()
        self._btn_script_trad.clicked.connect(lambda: self._set_script_mode(ScriptMode.TRADITIONAL))
        sl_h.addWidget(self._btn_script_trad, 1)
        self._script_track = script_track
        cl.addWidget(script_track)

        # Accuracy Mode (full-width 3-way pill)
        self._accuracy_lbl = QLabel()
        cl.addWidget(self._accuracy_lbl)
        acc_track = QFrame()
        acc_track.setObjectName("SegTrack")
        al_h = QHBoxLayout(acc_track)
        al_h.setContentsMargins(3, 3, 3, 3)
        al_h.setSpacing(3)
        self._btn_acc_fast = QPushButton()
        self._btn_acc_fast.clicked.connect(lambda: self._set_accuracy_mode("fast"))
        al_h.addWidget(self._btn_acc_fast, 1)
        self._btn_acc_balanced = QPushButton()
        self._btn_acc_balanced.clicked.connect(lambda: self._set_accuracy_mode("balanced"))
        al_h.addWidget(self._btn_acc_balanced, 1)
        self._btn_acc_accurate = QPushButton()
        self._btn_acc_accurate.clicked.connect(lambda: self._set_accuracy_mode("accurate"))
        al_h.addWidget(self._btn_acc_accurate, 1)
        self._acc_track = acc_track
        cl.addWidget(acc_track)

        # Enhance Decoding (inline label + status icon ↔ Off/On toggle)
        enh_row = QHBoxLayout()
        enh_row.setSpacing(8)
        self._enhance_lbl = QLabel()
        enh_row.addWidget(self._enhance_lbl)
        self._enhance_spinner = _SpinnerWidget(14)
        self._enhance_spinner.setVisible(False)
        enh_row.addWidget(self._enhance_spinner)
        self._enhance_status_lbl = QLabel("")
        self._enhance_status_lbl.setFixedWidth(20)
        self._enhance_status_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        enh_row.addWidget(self._enhance_status_lbl)
        enh_row.addStretch(1)
        enh_track = QFrame()
        enh_track.setObjectName("SegTrack")
        enh_track.setFixedWidth(124)
        el_h = QHBoxLayout(enh_track)
        el_h.setContentsMargins(3, 3, 3, 3)
        el_h.setSpacing(3)
        self._btn_enhance_off = QPushButton()
        self._btn_enhance_off.clicked.connect(lambda: self._set_enhance_decoding(False))
        el_h.addWidget(self._btn_enhance_off, 1)
        self._btn_enhance_on = QPushButton()
        self._btn_enhance_on.clicked.connect(lambda: self._set_enhance_decoding(True))
        el_h.addWidget(self._btn_enhance_on, 1)
        self._enhance_track = enh_track
        enh_row.addWidget(enh_track)
        cl.addLayout(enh_row)

        # Optimize Mode (inline label ↔ Off/On toggle, plus optional Eco/Balanced/Turbo)
        opt_row = QHBoxLayout()
        opt_row.setSpacing(8)
        self._optimize_lbl = QLabel()
        opt_row.addWidget(self._optimize_lbl)
        opt_row.addStretch(1)
        opt_track = QFrame()
        opt_track.setObjectName("SegTrack")
        opt_track.setFixedWidth(124)
        ol_h = QHBoxLayout(opt_track)
        ol_h.setContentsMargins(3, 3, 3, 3)
        ol_h.setSpacing(3)
        self._btn_opt_off = QPushButton()
        self._btn_opt_off.clicked.connect(lambda: self._set_optimize_mode(False))
        ol_h.addWidget(self._btn_opt_off, 1)
        self._btn_opt_on = QPushButton()
        self._btn_opt_on.clicked.connect(lambda: self._set_optimize_mode(True))
        ol_h.addWidget(self._btn_opt_on, 1)
        self._opt_track = opt_track
        opt_row.addWidget(opt_track)
        cl.addLayout(opt_row)

        self._opt_profile_track = QFrame()
        self._opt_profile_track.setObjectName("SegTrack")
        opl_h = QHBoxLayout(self._opt_profile_track)
        opl_h.setContentsMargins(3, 3, 3, 3)
        opl_h.setSpacing(3)
        self._btn_opt_eco = QPushButton()
        self._btn_opt_eco.clicked.connect(lambda: self._set_optimize_profile("eco"))
        opl_h.addWidget(self._btn_opt_eco, 1)
        self._btn_opt_balanced = QPushButton()
        self._btn_opt_balanced.clicked.connect(lambda: self._set_optimize_profile("balanced"))
        opl_h.addWidget(self._btn_opt_balanced, 1)
        self._btn_opt_turbo = QPushButton()
        self._btn_opt_turbo.clicked.connect(lambda: self._set_optimize_profile("turbo"))
        opl_h.addWidget(self._btn_opt_turbo, 1)
        cl.addWidget(self._opt_profile_track)

        ram_row = QHBoxLayout()
        ram_row.setSpacing(12)
        self._ram_limit_lbl = QLabel()
        ram_row.addWidget(self._ram_limit_lbl)
        ram_row.addStretch(1)
        self._spin_ram_limit = QSpinBox()
        self._spin_ram_limit.setRange(512, max(512, self._max_ram_cap_mb))
        self._spin_ram_limit.setSingleStep(256)
        self._spin_ram_limit.setSuffix(" MB")
        self._spin_ram_limit.setFixedWidth(112)
        self._spin_ram_limit.setValue(self._max_ram_mb)
        self._spin_ram_limit.valueChanged.connect(self._on_max_ram_changed)
        ram_row.addWidget(self._spin_ram_limit)
        cl.addLayout(ram_row)

        # ── STAGE 4 EDITOR (visible only when user accesses Stage 4) ──
        self._editor_settings_group = QWidget()
        self._editor_settings_group.setObjectName("TransparentPane")
        eg_l = QVBoxLayout(self._editor_settings_group)
        eg_l.setContentsMargins(0, 0, 0, 0)
        eg_l.setSpacing(10)
        eg_l.addWidget(_divider())
        eg_l.addWidget(_section_header("_sec_editor_lbl"))

        undo_row = QHBoxLayout()
        undo_row.setSpacing(12)
        self._max_undo_lbl = QLabel()
        undo_row.addWidget(self._max_undo_lbl)
        undo_row.addStretch(1)
        self._spin_max_undo = QSpinBox()
        self._spin_max_undo.setRange(5, 200)
        self._spin_max_undo.setSingleStep(5)
        self._spin_max_undo.setFixedWidth(96)
        self._spin_max_undo.setValue(self._editor_max_undo)
        self._spin_max_undo.valueChanged.connect(self._on_editor_max_undo_changed)
        undo_row.addWidget(self._spin_max_undo)
        eg_l.addLayout(undo_row)
        self._editor_settings_group.setVisible(False)
        cl.addWidget(self._editor_settings_group)

        action = QWidgetAction(self._settings_menu)
        action.setDefaultWidget(card)
        self._settings_menu.addAction(action)

    def _populate_lang_combo(self) -> None:
        self._lang_combo.blockSignals(True)
        self._lang_combo.clear()
        for code in self._i18n.available_languages():
            label = code.upper()
            lf = self._i18n.locales_dir / f"{code}.json"
            if lf.exists():
                try:
                    data = json.loads(lf.read_text(encoding="utf-8"))
                    if isinstance(data, dict) and data.get("_language_name"):
                        label = str(data["_language_name"])
                except Exception:
                    pass
            self._lang_combo.addItem(label, code)
        idx = self._lang_combo.findData(self._i18n.lang)
        if idx >= 0:
            self._lang_combo.setCurrentIndex(idx)
        self._lang_combo.blockSignals(False)

    def _on_lang_combo_changed(self, index: int) -> None:
        code = self._lang_combo.itemData(index)
        if code and code != self._i18n.lang:
            self._i18n.set_language(str(code))
            self._apply_translations()

    def _build_footer(self) -> QFrame:
        bar = QFrame()
        bar.setObjectName("FooterBar")
        bar.setFixedHeight(36)
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(20, 0, 20, 0)

        self._footer_left = QLabel()
        self._footer_left.setObjectName("DotIndicator")
        layout.addWidget(self._footer_left)
        layout.addStretch(1)

        self._footer_right = QLabel()
        self._footer_right.setObjectName("Muted")
        layout.addWidget(self._footer_right)
        return bar

    # ------------------------------------------------------------------ Screen 1: Extract
    def _build_extract_view(self) -> QWidget:
        page = QWidget()
        outer = QVBoxLayout(page)
        outer.setContentsMargins(24, 20, 24, 20)
        outer.setSpacing(16)

        # Title area
        hdr = QVBoxLayout()
        hdr.setSpacing(4)
        self._extract_title_lbl = QLabel()
        self._extract_title_lbl.setObjectName("PageTitle")
        hdr.addWidget(self._extract_title_lbl)
        self._extract_sub_lbl = QLabel()
        self._extract_sub_lbl.setObjectName("PageSubtitle")
        hdr.addWidget(self._extract_sub_lbl)
        outer.addLayout(hdr)

        # Two-column content
        row = QHBoxLayout()
        row.setSpacing(16)

        # Left card: Video preview
        left = QFrame()
        left.setObjectName("Card")
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        ll.setSpacing(0)

        l_top = QHBoxLayout()
        l_top.setContentsMargins(16, 12, 16, 12)
        self._preview_title_lbl = QLabel()
        self._preview_title_lbl.setObjectName("CardTitle")
        l_top.addWidget(self._preview_title_lbl)
        l_top.addStretch(1)
        self._preview_file_lbl = QLabel()
        self._preview_file_lbl.setObjectName("Muted")
        l_top.addWidget(self._preview_file_lbl)
        ll.addLayout(l_top)
        ll.addWidget(_divider())

        stage_wrap = QWidget()
        stage_wrap.setObjectName("TransparentPane")
        sw_l = QVBoxLayout(stage_wrap)
        sw_l.setContentsMargins(12, 12, 12, 10)
        sw_l.setSpacing(10)

        self._preview_stack = QStackedWidget()
        # Page 0: Empty state
        empty = QFrame()
        empty.setObjectName("PreviewStage")
        el = QVBoxLayout(empty)
        el.setAlignment(Qt.AlignmentFlag.AlignCenter)
        el.setSpacing(10)

        self._video_empty_icon = QFrame()
        self._video_empty_icon.setObjectName("IconBadge")
        self._video_empty_icon.setFixedSize(44, 44)
        vi_l = QVBoxLayout(self._video_empty_icon)
        vi_l.setContentsMargins(0, 0, 0, 0)
        vi_l.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._video_icon_lbl = QLabel()
        vi_l.addWidget(self._video_icon_lbl)
        el.addWidget(self._video_empty_icon, 0, Qt.AlignmentFlag.AlignCenter)

        self._empty_video_title = QLabel()
        self._empty_video_title.setObjectName("EmptyTitle")
        self._empty_video_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        el.addWidget(self._empty_video_title)

        self._empty_video_hint = QLabel()
        self._empty_video_hint.setObjectName("Muted")
        self._empty_video_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        el.addWidget(self._empty_video_hint)

        self._btn_open_video = QPushButton()
        self._btn_open_video.setObjectName("Primary")
        self._btn_open_video.setMinimumHeight(36)
        self._btn_open_video.clicked.connect(self._open_video)
        el.addSpacing(4)
        el.addWidget(self._btn_open_video, 0, Qt.AlignmentFlag.AlignCenter)
        self._preview_stack.addWidget(empty)

        # Page 1: Interactive ROI canvas
        self._roi_canvas = ROICanvas()
        self._preview_stack.addWidget(self._roi_canvas)
        sw_l.addWidget(self._preview_stack, 1)

        # Bottom scrubber row
        scrub = QHBoxLayout()
        scrub.setSpacing(12)
        self._scrub_play_lbl = QLabel()
        self._scrub_play_lbl.setFixedSize(16, 16)
        self._scrub_play_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        scrub.addWidget(self._scrub_play_lbl)

        self._scrub_time_lbl = QLabel("00:00:00")
        self._scrub_time_lbl.setObjectName("MonoReadout")
        self._scrub_time_lbl.setMinimumWidth(64)
        scrub.addWidget(self._scrub_time_lbl)

        self._scrub_slider = QSlider(Qt.Orientation.Horizontal)
        self._scrub_slider.setRange(0, 100)
        self._scrub_slider.valueChanged.connect(self._on_scrub_change)
        scrub.addWidget(self._scrub_slider, 1)

        self._btn_reset = QPushButton()
        self._btn_reset.setObjectName("GhostBtn")
        self._btn_reset.clicked.connect(
            lambda: self._roi_canvas.set_roi(ROIRect(x=0.06, y=0.78, w=0.88, h=0.17))
        )
        scrub.addWidget(self._btn_reset)
        sw_l.addLayout(scrub)

        ll.addWidget(stage_wrap, 1)
        row.addWidget(left, 1)

        # Right card: Extraction setup
        right = QFrame()
        right.setObjectName("Card")
        right.setFixedWidth(320)
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.setSpacing(0)

        r_hdr = QHBoxLayout()
        r_hdr.setContentsMargins(16, 12, 16, 12)
        self._setup_title_lbl = QLabel()
        self._setup_title_lbl.setObjectName("CardTitle")
        r_hdr.addWidget(self._setup_title_lbl)
        rl.addLayout(r_hdr)
        rl.addWidget(_divider())

        r_body = QVBoxLayout()
        r_body.setContentsMargins(16, 16, 16, 16)
        r_body.setSpacing(12)

        # Step 1
        s1 = QHBoxLayout()
        s1.setSpacing(10)
        s1_badge = QLabel("1")
        s1_badge.setObjectName("StepBadge")
        s1_badge.setFixedSize(22, 22)
        s1_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        s1.addWidget(s1_badge, 0, Qt.AlignmentFlag.AlignTop)
        s1_txt = QVBoxLayout()
        s1_txt.setSpacing(2)
        self._step1_title = QLabel()
        self._step1_desc = QLabel()
        self._step1_desc.setObjectName("Muted")
        s1_txt.addWidget(self._step1_title)
        s1_txt.addWidget(self._step1_desc)
        s1.addLayout(s1_txt, 1)
        r_body.addLayout(s1)

        # Step 2
        s2 = QHBoxLayout()
        s2.setSpacing(10)
        s2_badge = QLabel("2")
        s2_badge.setObjectName("StepBadge")
        s2_badge.setFixedSize(22, 22)
        s2_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        s2.addWidget(s2_badge, 0, Qt.AlignmentFlag.AlignTop)
        s2_txt = QVBoxLayout()
        s2_txt.setSpacing(2)
        self._step2_title = QLabel()
        self._step2_desc = QLabel()
        self._step2_desc.setObjectName("Muted")
        s2_txt.addWidget(self._step2_title)
        s2_txt.addWidget(self._step2_desc)
        s2.addLayout(s2_txt, 1)
        r_body.addLayout(s2)

        r_body.addSpacing(2)
        r_body.addWidget(_divider())
        r_body.addSpacing(2)

        self._settings_sec_lbl = QLabel()
        self._settings_sec_lbl.setObjectName("MutedBold")
        r_body.addWidget(self._settings_sec_lbl)

        # Sampling rate row
        fps_row = QHBoxLayout()
        self._fps_lbl = QLabel()
        self._fps_lbl.setObjectName("MutedBold")
        fps_row.addWidget(self._fps_lbl)
        fps_row.addStretch(1)
        fps_box = QFrame()
        fps_box.setObjectName("ValueBox")
        fb_l = QHBoxLayout(fps_box)
        fb_l.setContentsMargins(10, 4, 10, 4)
        self._fps_val_lbl = QLabel("2.0")
        self._fps_val_lbl.setObjectName("MonoReadout")
        fb_l.addWidget(self._fps_val_lbl)
        fps_row.addWidget(fps_box)
        self._fps_unit_lbl = QLabel("fps")
        self._fps_unit_lbl.setObjectName("Muted")
        fps_row.addWidget(self._fps_unit_lbl)
        r_body.addLayout(fps_row)

        self._fps_slider = QSlider(Qt.Orientation.Horizontal)
        self._fps_slider.setRange(1, 10)
        self._fps_slider.setValue(4)
        self._fps_slider.valueChanged.connect(
            lambda v: self._fps_val_lbl.setText(f"{v * 0.5:.1f}")
        )
        r_body.addWidget(self._fps_slider)

        # Sensitivity row (1..20)
        sens_row = QHBoxLayout()
        self._sens_lbl = QLabel()
        self._sens_lbl.setObjectName("MutedBold")
        sens_row.addWidget(self._sens_lbl)
        sens_row.addStretch(1)
        sens_box = QFrame()
        sens_box.setObjectName("ValueBox")
        sb_l = QHBoxLayout(sens_box)
        sb_l.setContentsMargins(10, 4, 10, 4)
        self._sens_val_lbl = QLabel("15")
        self._sens_val_lbl.setObjectName("MonoReadout")
        sb_l.addWidget(self._sens_val_lbl)
        sens_row.addWidget(sens_box)
        sens_cap_lbl = QLabel("/ 20")
        sens_cap_lbl.setObjectName("Muted")
        sens_row.addWidget(sens_cap_lbl)
        r_body.addLayout(sens_row)

        self._sens_slider = QSlider(Qt.Orientation.Horizontal)
        self._sens_slider.setRange(1, 20)
        self._sens_slider.setValue(15)
        self._sens_slider.valueChanged.connect(
            lambda v: self._sens_val_lbl.setText(str(v))
        )
        r_body.addWidget(self._sens_slider)

        # Recognition language readout
        lang_row = QHBoxLayout()
        self._rec_lang_lbl = QLabel()
        self._rec_lang_lbl.setObjectName("Muted")
        lang_row.addWidget(self._rec_lang_lbl)
        lang_row.addStretch(1)
        self._rec_lang_val_lbl = QLabel()
        lang_row.addWidget(self._rec_lang_val_lbl)
        r_body.addLayout(lang_row)

        r_body.addStretch(1)

        # Progress bar (visible while extracting)
        self._progress_bar = QProgressBar()
        self._progress_bar.setRange(0, 1000)
        self._progress_bar.setValue(0)
        self._progress_bar.setTextVisible(False)
        self._progress_bar.setVisible(False)
        r_body.addWidget(self._progress_bar)

        self._btn_start = QPushButton()
        self._btn_start.setObjectName("Primary")
        self._btn_start.setMinimumHeight(38)
        self._btn_start.setEnabled(False)
        self._btn_start.clicked.connect(self._start_extraction)
        r_body.addWidget(self._btn_start)

        # Running controls (Pause / Stop)
        self._run_ctrl_row = QWidget()
        self._run_ctrl_row.setObjectName("TransparentPane")
        rc_l = QHBoxLayout(self._run_ctrl_row)
        rc_l.setContentsMargins(0, 0, 0, 0)
        rc_l.setSpacing(6)
        self._btn_pause = QPushButton()
        self._btn_pause.clicked.connect(self._toggle_pause)
        rc_l.addWidget(self._btn_pause)
        self._btn_stop = QPushButton()
        self._btn_stop.setObjectName("Danger")
        self._btn_stop.clicked.connect(self._stop_extraction)
        rc_l.addWidget(self._btn_stop)
        self._run_ctrl_row.setVisible(False)
        r_body.addWidget(self._run_ctrl_row)

        rl.addLayout(r_body, 1)
        row.addWidget(right)
        outer.addLayout(row, 1)
        return page

    # ------------------------------------------------------------------ Screen 2: Review
    def _build_review_view(self) -> QWidget:
        page = QWidget()
        outer = QVBoxLayout(page)
        outer.setContentsMargins(24, 20, 24, 20)
        outer.setSpacing(16)

        # Header row: title left + Export dropdown right
        hdr_row = QHBoxLayout()
        hdr_txt = QVBoxLayout()
        hdr_txt.setSpacing(4)
        self._review_title_lbl = QLabel()
        self._review_title_lbl.setObjectName("PageTitle")
        hdr_txt.addWidget(self._review_title_lbl)
        self._review_sub_lbl = QLabel()
        self._review_sub_lbl.setObjectName("PageSubtitle")
        hdr_txt.addWidget(self._review_sub_lbl)
        hdr_row.addLayout(hdr_txt, 1)

        self._btn_export = QToolButton()
        self._btn_export.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self._btn_export.setMinimumHeight(34)
        self._export_menu = QMenu(self)
        self._act_export_srt = QAction(self._export_menu)
        self._act_export_srt.triggered.connect(self._export_srt)
        self._act_export_txt = QAction(self._export_menu)
        self._act_export_txt.triggered.connect(self._export_txt)
        self._act_txt_ts = QAction(self._export_menu)
        self._act_txt_ts.setCheckable(True)
        self._act_txt_ts.setChecked(False)
        self._act_txt_ts.toggled.connect(lambda v: setattr(self, "_txt_include_ts", v))
        self._export_menu.addAction(self._act_export_srt)
        self._export_menu.addAction(self._act_export_txt)
        self._export_menu.addSeparator()
        self._export_menu.addAction(self._act_txt_ts)
        self._btn_export.setMenu(self._export_menu)
        hdr_row.addWidget(self._btn_export, 0, Qt.AlignmentFlag.AlignBottom)
        outer.addLayout(hdr_row)

        # Two cards: Subtitles (left ~62%) | Subtitle inspector (right ~38%)
        split = QHBoxLayout()
        split.setSpacing(16)

        left = QFrame()
        left.setObjectName("Card")
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        ll.setSpacing(0)

        l_top = QHBoxLayout()
        l_top.setContentsMargins(16, 10, 14, 10)
        l_title_col = QVBoxLayout()
        l_title_col.setSpacing(1)
        self._subtitles_title_lbl = QLabel()
        self._subtitles_title_lbl.setObjectName("CardTitle")
        l_title_col.addWidget(self._subtitles_title_lbl)
        self._subtitles_hint_lbl = QLabel()
        self._subtitles_hint_lbl.setObjectName("Muted")
        self._subtitles_hint_lbl.setStyleSheet("font-size: 11px; font-weight: normal;")
        l_title_col.addWidget(self._subtitles_hint_lbl)
        l_top.addLayout(l_title_col, 1)

        flt_track = QFrame()
        flt_track.setObjectName("SegTrack")
        ft_l = QHBoxLayout(flt_track)
        ft_l.setContentsMargins(3, 3, 3, 3)
        ft_l.setSpacing(3)
        self._filter_all_btn = QPushButton()
        self._filter_all_btn.clicked.connect(lambda: self._set_filter("all"))
        ft_l.addWidget(self._filter_all_btn)
        self._filter_check_btn = QPushButton()
        self._filter_check_btn.clicked.connect(lambda: self._set_filter("check"))
        ft_l.addWidget(self._filter_check_btn)
        l_top.addWidget(flt_track)
        ll.addLayout(l_top)
        ll.addWidget(_divider())

        # Table header + stacked empty/table
        self._table_stack = QStackedWidget()
        self._table = _SubtitleTableWidget(0, 6)
        self._table.verticalHeader().setVisible(False)
        self._table.verticalHeader().setDefaultSectionSize(32)
        self._table.setAlternatingRowColors(True)
        hdr = self._table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(5, QHeaderView.ResizeMode.Stretch)
        self._table.itemSelectionChanged.connect(self._on_row_select)
        self._table.rowMergeRequested.connect(self._on_row_merge_requested)
        self._undo_shortcut = QShortcut(QKeySequence.StandardKey.Undo, left)
        self._undo_shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self._undo_shortcut.activated.connect(self._undo_merge)

        # Empty table page
        empty_rev = QWidget()
        empty_rev.setObjectName("TransparentPane")
        er_l = QVBoxLayout(empty_rev)
        er_l.setAlignment(Qt.AlignmentFlag.AlignCenter)
        er_l.setSpacing(10)
        er_badge = QFrame()
        er_badge.setObjectName("IconBadge")
        er_badge.setFixedSize(44, 44)
        eb_l = QVBoxLayout(er_badge)
        eb_l.setContentsMargins(0, 0, 0, 0)
        eb_l.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._review_icon_lbl = QLabel()
        eb_l.addWidget(self._review_icon_lbl)
        er_l.addWidget(er_badge, 0, Qt.AlignmentFlag.AlignCenter)

        self._empty_rev_title = QLabel()
        self._empty_rev_title.setObjectName("EmptyTitle")
        er_l.addWidget(self._empty_rev_title, 0, Qt.AlignmentFlag.AlignCenter)
        self._empty_rev_hint = QLabel()
        self._empty_rev_hint.setObjectName("Muted")
        er_l.addWidget(self._empty_rev_hint, 0, Qt.AlignmentFlag.AlignCenter)
        self._btn_go_extract = QPushButton()
        self._btn_go_extract.clicked.connect(lambda: self._switch_tab("extract"))
        er_l.addSpacing(4)
        er_l.addWidget(self._btn_go_extract, 0, Qt.AlignmentFlag.AlignCenter)

        self._table_stack.addWidget(empty_rev)
        self._table_stack.addWidget(self._table)
        ll.addWidget(self._table_stack, 1)

        ll.addWidget(_divider())
        l_bot = QHBoxLayout()
        l_bot.setContentsMargins(16, 10, 14, 10)
        l_bot.setSpacing(8)
        self._counts_lbl = QLabel()
        self._counts_lbl.setObjectName("Muted")
        l_bot.addWidget(self._counts_lbl)
        l_bot.addStretch(1)
        self._btn_undo_merge = QPushButton()
        self._btn_undo_merge.clicked.connect(self._undo_merge)
        self._btn_undo_merge.setVisible(False)
        l_bot.addWidget(self._btn_undo_merge)
        self._btn_approve_all = QPushButton()
        self._btn_approve_all.clicked.connect(self._approve_all_flagged)
        l_bot.addWidget(self._btn_approve_all)
        ll.addLayout(l_bot)
        split.addWidget(left, 62)

        # Right card: Subtitle inspector
        right = QFrame()
        right.setObjectName("Card")
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.setSpacing(0)

        r_top = QHBoxLayout()
        r_top.setContentsMargins(16, 12, 16, 12)
        self._inspector_title_lbl = QLabel()
        self._inspector_title_lbl.setObjectName("CardTitle")
        r_top.addWidget(self._inspector_title_lbl)
        rl.addLayout(r_top)
        rl.addWidget(_divider())

        self._inspector_stack = QStackedWidget()
        # Empty inspector page
        empty_ins = QWidget()
        empty_ins.setObjectName("TransparentPane")
        ei_l = QVBoxLayout(empty_ins)
        ei_l.setAlignment(Qt.AlignmentFlag.AlignCenter)
        ei_l.setSpacing(10)
        ei_badge = QFrame()
        ei_badge.setObjectName("IconBadge")
        ei_badge.setFixedSize(44, 44)
        eib_l = QVBoxLayout(ei_badge)
        eib_l.setContentsMargins(0, 0, 0, 0)
        eib_l.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._inspect_icon_lbl = QLabel()
        eib_l.addWidget(self._inspect_icon_lbl)
        ei_l.addWidget(ei_badge, 0, Qt.AlignmentFlag.AlignCenter)

        self._empty_ins_title = QLabel()
        self._empty_ins_title.setObjectName("EmptyTitle")
        ei_l.addWidget(self._empty_ins_title, 0, Qt.AlignmentFlag.AlignCenter)
        self._empty_ins_hint = QLabel()
        self._empty_ins_hint.setObjectName("Muted")
        self._empty_ins_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        ei_l.addWidget(self._empty_ins_hint, 0, Qt.AlignmentFlag.AlignCenter)
        self._inspector_stack.addWidget(empty_ins)

        # Populated inspector page
        ins = QWidget()
        ins.setObjectName("TransparentPane")
        il = QVBoxLayout(ins)
        il.setContentsMargins(16, 14, 16, 14)
        il.setSpacing(10)

        self._thumb_label = QLabel()
        self._thumb_label.setObjectName("ThumbBox")
        self._thumb_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._thumb_label.setMinimumHeight(108)
        il.addWidget(self._thumb_label)

        self._reason_label = QLabel("")
        self._reason_label.setWordWrap(True)
        il.addWidget(self._reason_label)

        ts_grid = QGridLayout()
        ts_grid.setSpacing(8)
        self._start_lbl = QLabel()
        self._start_lbl.setObjectName("Muted")
        ts_grid.addWidget(self._start_lbl, 0, 0)
        self._edit_start = QLineEdit()
        self._edit_start.setObjectName("MonoReadout")
        ts_grid.addWidget(self._edit_start, 0, 1)
        self._end_lbl = QLabel()
        self._end_lbl.setObjectName("Muted")
        ts_grid.addWidget(self._end_lbl, 0, 2)
        self._edit_end = QLineEdit()
        self._edit_end.setObjectName("MonoReadout")
        ts_grid.addWidget(self._edit_end, 0, 3)
        il.addLayout(ts_grid)

        self._edit_text = QTextEdit()
        il.addWidget(self._edit_text, 1)

        btns = QGridLayout()
        btns.setSpacing(8)
        self._btn_approve_next = QPushButton()
        self._btn_approve_next.setObjectName("ApproveBtn")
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
        il.addLayout(btns)

        self._inspector_stack.addWidget(ins)
        rl.addWidget(self._inspector_stack, 1)
        split.addWidget(right, 38)

        outer.addLayout(split, 1)
        return page

    # ------------------------------------------------------------------ Screen 3: Translate
    def _build_translate_view(self) -> QWidget:
        page = QWidget()
        outer = QVBoxLayout(page)
        outer.setContentsMargins(22, 18, 22, 18)
        outer.setSpacing(14)

        # Header row: title left | Feature-only API Settings + Translate + Export right
        hdr_row = QHBoxLayout()
        hdr_txt = QVBoxLayout()
        hdr_txt.setSpacing(3)
        self._tr_title_lbl = QLabel()
        self._tr_title_lbl.setObjectName("PageTitle")
        hdr_txt.addWidget(self._tr_title_lbl)
        self._tr_sub_lbl = QLabel()
        self._tr_sub_lbl.setObjectName("PageSubtitle")
        hdr_txt.addWidget(self._tr_sub_lbl)
        hdr_row.addLayout(hdr_txt, 1)

        ctrl_row = QHBoxLayout()
        ctrl_row.setSpacing(8)
        self._btn_tr_settings = QPushButton()
        self._btn_tr_settings.setMinimumHeight(34)
        self._btn_tr_settings.clicked.connect(lambda: self._open_translate_settings(gate_mode=False))
        ctrl_row.addWidget(self._btn_tr_settings)

        self._btn_tr_missing = QPushButton()
        self._btn_tr_missing.setMinimumHeight(34)
        self._btn_tr_missing.clicked.connect(lambda: self._start_batch_translate(untranslated_only=True))
        self._btn_tr_missing.setVisible(False)
        ctrl_row.addWidget(self._btn_tr_missing)

        self._btn_tr_run = QPushButton()
        self._btn_tr_run.setObjectName("Primary")
        self._btn_tr_run.setMinimumHeight(34)
        self._btn_tr_run.clicked.connect(lambda: self._start_batch_translate(untranslated_only=False))
        ctrl_row.addWidget(self._btn_tr_run)

        self._btn_tr_stop = QPushButton()
        self._btn_tr_stop.setObjectName("Danger")
        self._btn_tr_stop.setMinimumHeight(34)
        self._btn_tr_stop.clicked.connect(self._stop_translation)
        self._btn_tr_stop.setVisible(False)
        ctrl_row.addWidget(self._btn_tr_stop)

        self._btn_tr_export = QToolButton()
        self._btn_tr_export.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self._btn_tr_export.setMinimumHeight(34)
        self._tr_export_menu = QMenu(self)
        self._act_export_bilingual = QAction(self._tr_export_menu)
        self._act_export_bilingual.triggered.connect(
            lambda: self._export_translated_srt(SrtExportMode.BILINGUAL)
        )
        self._act_export_translated = QAction(self._tr_export_menu)
        self._act_export_translated.triggered.connect(
            lambda: self._export_translated_srt(SrtExportMode.TRANSLATED)
        )
        self._tr_export_menu.addAction(self._act_export_bilingual)
        self._tr_export_menu.addAction(self._act_export_translated)
        self._btn_tr_export.setMenu(self._tr_export_menu)
        ctrl_row.addWidget(self._btn_tr_export)
        hdr_row.addLayout(ctrl_row)
        outer.addLayout(hdr_row)

        # Progress strip (shown while batch translating)
        self._tr_progress_wrap = QFrame()
        self._tr_progress_wrap.setObjectName("Card")
        pw_l = QVBoxLayout(self._tr_progress_wrap)
        pw_l.setContentsMargins(14, 10, 14, 10)
        pw_l.setSpacing(6)
        self._tr_progress_lbl = QLabel()
        pw_l.addWidget(self._tr_progress_lbl)
        self._tr_progress_bar = QProgressBar()
        self._tr_progress_bar.setRange(0, 1000)
        pw_l.addWidget(self._tr_progress_bar)
        self._tr_progress_wrap.setVisible(False)
        outer.addWidget(self._tr_progress_wrap)

        # Split: 2-col Approved subtitles table (left) | Focused Inspector (right)
        split = QHBoxLayout()
        split.setSpacing(16)

        left = QFrame()
        left.setObjectName("Card")
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        ll.setSpacing(0)

        l_top = QHBoxLayout()
        l_top.setContentsMargins(16, 12, 16, 12)
        self._tr_list_title_lbl = QLabel()
        self._tr_list_title_lbl.setObjectName("CardTitle")
        l_top.addWidget(self._tr_list_title_lbl)
        l_top.addStretch(1)
        ll.addLayout(l_top)
        ll.addWidget(_divider())

        self._tr_table_stack = QStackedWidget()
        empty_tr = QWidget()
        empty_tr.setObjectName("TransparentPane")
        et_l = QVBoxLayout(empty_tr)
        et_l.setAlignment(Qt.AlignmentFlag.AlignCenter)
        et_l.setSpacing(10)
        et_badge = QFrame()
        et_badge.setObjectName("IconBadge")
        et_badge.setFixedSize(44, 44)
        etb_l = QVBoxLayout(et_badge)
        etb_l.setContentsMargins(0, 0, 0, 0)
        etb_l.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._tr_icon_lbl = QLabel()
        etb_l.addWidget(self._tr_icon_lbl)
        et_l.addWidget(et_badge, 0, Qt.AlignmentFlag.AlignCenter)
        self._tr_empty_title = QLabel()
        self._tr_empty_title.setObjectName("EmptyTitle")
        et_l.addWidget(self._tr_empty_title, 0, Qt.AlignmentFlag.AlignCenter)
        self._tr_empty_hint = QLabel()
        self._tr_empty_hint.setObjectName("Muted")
        et_l.addWidget(self._tr_empty_hint, 0, Qt.AlignmentFlag.AlignCenter)
        self._btn_go_review = QPushButton()
        self._btn_go_review.clicked.connect(lambda: self._switch_tab("review"))
        et_l.addSpacing(4)
        et_l.addWidget(self._btn_go_review, 0, Qt.AlignmentFlag.AlignCenter)

        # Focused 2-column table ONLY: Original (ZH) | Vietnamese (VI) — no drag-to-merge!
        self._tr_table = QTableWidget(0, 2)
        self._tr_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._tr_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self._tr_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._tr_table.verticalHeader().setVisible(False)
        self._tr_table.verticalHeader().setDefaultSectionSize(34)
        self._tr_table.setAlternatingRowColors(True)
        tr_hdr = self._tr_table.horizontalHeader()
        tr_hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        tr_hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self._tr_table.itemSelectionChanged.connect(self._on_tr_row_select)

        self._tr_table_stack.addWidget(empty_tr)
        self._tr_table_stack.addWidget(self._tr_table)
        ll.addWidget(self._tr_table_stack, 1)

        ll.addWidget(_divider())
        l_bot = QHBoxLayout()
        l_bot.setContentsMargins(16, 10, 14, 10)
        self._tr_counts_lbl = QLabel()
        self._tr_counts_lbl.setObjectName("Muted")
        l_bot.addWidget(self._tr_counts_lbl)
        l_bot.addStretch(1)
        ll.addLayout(l_bot)
        split.addWidget(left, 56)

        # Right card: Focused Subtitle inspector (Original + Vietnamese + Save, Jump to frame, Re-translate)
        right = QFrame()
        right.setObjectName("Card")
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.setSpacing(0)

        r_top = QHBoxLayout()
        r_top.setContentsMargins(16, 12, 16, 12)
        self._tr_ins_title_lbl = QLabel()
        self._tr_ins_title_lbl.setObjectName("CardTitle")
        r_top.addWidget(self._tr_ins_title_lbl)
        rl.addLayout(r_top)
        rl.addWidget(_divider())

        self._tr_ins_stack = QStackedWidget()
        empty_ins = QWidget()
        empty_ins.setObjectName("TransparentPane")
        ei_l = QVBoxLayout(empty_ins)
        ei_l.setAlignment(Qt.AlignmentFlag.AlignCenter)
        ei_l.setSpacing(10)
        ei_badge = QFrame()
        ei_badge.setObjectName("IconBadge")
        ei_badge.setFixedSize(44, 44)
        eib_l = QVBoxLayout(ei_badge)
        eib_l.setContentsMargins(0, 0, 0, 0)
        eib_l.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._tr_inspect_icon_lbl = QLabel()
        eib_l.addWidget(self._tr_inspect_icon_lbl)
        ei_l.addWidget(ei_badge, 0, Qt.AlignmentFlag.AlignCenter)
        self._tr_empty_ins_title = QLabel()
        self._tr_empty_ins_title.setObjectName("EmptyTitle")
        ei_l.addWidget(self._tr_empty_ins_title, 0, Qt.AlignmentFlag.AlignCenter)
        self._tr_empty_ins_hint = QLabel()
        self._tr_empty_ins_hint.setObjectName("Muted")
        self._tr_empty_ins_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        ei_l.addWidget(self._tr_empty_ins_hint, 0, Qt.AlignmentFlag.AlignCenter)
        self._tr_ins_stack.addWidget(empty_ins)

        ins = QWidget()
        ins.setObjectName("TransparentPane")
        il = QVBoxLayout(ins)
        il.setContentsMargins(16, 14, 16, 14)
        il.setSpacing(10)

        self._tr_thumb_label = QLabel()
        self._tr_thumb_label.setObjectName("ThumbBox")
        self._tr_thumb_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._tr_thumb_label.setMinimumHeight(104)
        il.addWidget(self._tr_thumb_label)

        self._tr_orig_lbl = QLabel()
        self._tr_orig_lbl.setObjectName("Muted")
        il.addWidget(self._tr_orig_lbl)
        self._tr_edit_zh = QTextEdit()
        il.addWidget(self._tr_edit_zh, 1)

        self._tr_vi_lbl = QLabel()
        self._tr_vi_lbl.setObjectName("Muted")
        il.addWidget(self._tr_vi_lbl)
        self._tr_edit_vi = QTextEdit()
        il.addWidget(self._tr_edit_vi, 1)

        btns = QHBoxLayout()
        btns.setSpacing(8)
        self._btn_tr_save = QPushButton()
        self._btn_tr_save.setObjectName("Primary")
        self._btn_tr_save.setMinimumHeight(34)
        self._btn_tr_save.clicked.connect(self._tr_save_current)
        btns.addWidget(self._btn_tr_save, 1)

        self._btn_tr_jump = QPushButton()
        self._btn_tr_jump.setMinimumHeight(34)
        self._btn_tr_jump.clicked.connect(self._tr_jump_to_frame)
        btns.addWidget(self._btn_tr_jump, 1)

        self._btn_tr_retranslate = QPushButton()
        self._btn_tr_retranslate.setMinimumHeight(34)
        self._btn_tr_retranslate.clicked.connect(self._tr_retranslate_current)
        btns.addWidget(self._btn_tr_retranslate, 1)
        il.addLayout(btns)

        self._tr_ins_stack.addWidget(ins)
        rl.addWidget(self._tr_ins_stack, 1)
        split.addWidget(right, 44)

        outer.addLayout(split, 1)
        return page

    # ------------------------------------------------------------------ State & Theme
    def _repolish(self, widget: QWidget) -> None:
        widget.style().unpolish(widget)
        widget.style().polish(widget)

    def _switch_tab(self, name: str) -> None:
        if name == "translate" and not self._has_verified_translation_api():
            prev_tab = self._active_tab if self._active_tab in ("extract", "review") else "review"
            self._active_tab = "translate"
            self._stack.setCurrentIndex(2)
            self._nav_extract_btn.setObjectName("SegBtn")
            self._nav_review_btn.setObjectName("SegBtn")
            self._nav_translate_btn.setObjectName("SegBtnActive")
            self._nav_editor_btn.setObjectName("SegBtn")
            self._footer_right.setText(self._t("footer_translate_right"))
            self._repolish(self._nav_extract_btn)
            self._repolish(self._nav_review_btn)
            self._repolish(self._nav_translate_btn)
            self._repolish(self._nav_editor_btn)
            self._refresh_translate_table()
            self._update_translate_api_ui()
            if self._open_translate_settings(gate_mode=True) != QDialog.DialogCode.Accepted or not self._has_verified_translation_api():
                self._switch_tab(prev_tab)
                return
            self._update_translate_api_ui()
            self._update_footer_left()
            return

        self._active_tab = name
        if name == "extract":
            self._stack.setCurrentIndex(0)
            self._nav_extract_btn.setObjectName("SegBtnActive")
            self._nav_review_btn.setObjectName("SegBtn")
            self._nav_translate_btn.setObjectName("SegBtn")
            self._nav_editor_btn.setObjectName("SegBtn")
            self._footer_right.setText(self._t("footer_extract_right"))
        elif name == "translate":
            self._stack.setCurrentIndex(2)
            self._nav_translate_btn.setObjectName("SegBtnActive")
            self._nav_extract_btn.setObjectName("SegBtn")
            self._nav_review_btn.setObjectName("SegBtn")
            self._nav_editor_btn.setObjectName("SegBtn")
            self._footer_right.setText(self._t("footer_translate_right"))
            self._refresh_translate_table()
            self._update_translate_api_ui()
        elif name == "editor":
            self._stack.setCurrentIndex(3)
            self._nav_editor_btn.setObjectName("SegBtnActive")
            self._nav_extract_btn.setObjectName("SegBtn")
            self._nav_review_btn.setObjectName("SegBtn")
            self._nav_translate_btn.setObjectName("SegBtn")
            self._footer_right.setText(self._t("footer_editor_right"))
            self._sync_editor_session()
        else:
            self._stack.setCurrentIndex(1)
            self._nav_review_btn.setObjectName("SegBtnActive")
            self._nav_extract_btn.setObjectName("SegBtn")
            self._nav_translate_btn.setObjectName("SegBtn")
            self._nav_editor_btn.setObjectName("SegBtn")
            self._footer_right.setText(self._t("footer_review_right"))
        self._repolish(self._nav_extract_btn)
        self._repolish(self._nav_review_btn)
        self._repolish(self._nav_translate_btn)
        self._repolish(self._nav_editor_btn)
        self._editor_settings_group.setVisible(self._active_tab == "editor")
        self._update_footer_left()

    def _sync_editor_session(self) -> None:
        info = self._video_info
        self._editor_tab.sync_from_session(
            video_path=self._video_path,
            width=info.width if info is not None else 1920,
            height=info.height if info is not None else 1080,
            fps=info.fps if info is not None else 30.0,
            duration_ms=info.duration_ms if info is not None else 0,
            segments=self._segments,
        )

    def _set_filter(self, mode: str) -> None:
        self._filter_mode = mode
        self._update_filter_buttons()
        self._refresh_table()

    def _update_filter_buttons(self) -> None:
        if self._filter_mode == "all":
            self._filter_all_btn.setObjectName("SegBtnActive")
            self._filter_check_btn.setObjectName("SegBtn")
        else:
            self._filter_all_btn.setObjectName("SegBtn")
            self._filter_check_btn.setObjectName("SegBtnActive")
        self._repolish(self._filter_all_btn)
        self._repolish(self._filter_check_btn)

    def _settings_path(self) -> Path:
        return Path.cwd() / ".hardsub_cache" / "settings.json"

    def _load_local_settings(self) -> None:
        sp = self._settings_path()
        if not sp.exists():
            return
        try:
            data = json.loads(sp.read_text(encoding="utf-8"))
        except Exception:
            return
        if not isinstance(data, dict):
            return
        saved_enh = bool(data.get("enhance_decoding", False))
        self._ocr_use_gpu_det = bool(data.get("use_gpu_det", True))
        self._ocr_use_gpu_rec = bool(data.get("use_gpu_rec", True))
        self._optimize_mode = bool(data.get("optimize_mode", False))
        prof = str(data.get("optimize_profile", "balanced")).lower()
        self._optimize_profile = prof if prof in ("eco", "balanced", "turbo") else "balanced"
        acc = str(data.get("accuracy_mode", "balanced")).lower()
        self._accuracy_mode = acc if acc in ("fast", "balanced", "accurate") else "balanced"
        try:
            self._script_mode = ScriptMode(str(data.get("script_mode", ScriptMode.AUTO.value)))
        except ValueError:
            self._script_mode = ScriptMode.AUTO
        try:
            self._tr_provider = TranslationProvider(
                str(data.get("translation_provider", TranslationProvider.GEMINI.value))
            )
        except ValueError:
            self._tr_provider = TranslationProvider.GEMINI
        raw_models = data.get("translation_models")
        if isinstance(raw_models, dict):
            for k, v in raw_models.items():
                if str(k) and str(v).strip():
                    self._tr_models[str(k)] = str(v).strip()
        raw_keys = data.get("translation_api_keys")
        if isinstance(raw_keys, dict):
            self._tr_keys = {str(k): str(v) for k, v in raw_keys.items() if str(k)}
        raw_sigs = data.get("translation_verified_sigs")
        if isinstance(raw_sigs, dict):
            self._tr_verified_sigs = {str(k): str(v) for k, v in raw_sigs.items() if str(k) and str(v)}
        raw_avail = data.get("translation_available_models")
        if isinstance(raw_avail, dict):
            self._tr_available_models = {
                str(k): [str(m).strip() for m in v if str(m).strip()]
                for k, v in raw_avail.items()
                if str(k) and isinstance(v, list)
            }
        saved_max_undo = data.get("editor_max_undo")
        if isinstance(saved_max_undo, (int, float)):
            self._editor_max_undo = max(5, min(200, int(saved_max_undo)))
            self._spin_max_undo.blockSignals(True)
            self._spin_max_undo.setValue(self._editor_max_undo)
            self._spin_max_undo.blockSignals(False)
            self._editor_tab.set_max_undo(self._editor_max_undo)
        saved_max_ram = data.get("max_ram_mb")
        if isinstance(saved_max_ram, (int, float)) and int(saved_max_ram) > 0:
            self._max_ram_mb = clamp_ram_budget_mb(int(saved_max_ram))
            self._spin_ram_limit.blockSignals(True)
            self._spin_ram_limit.setValue(self._max_ram_mb)
            self._spin_ram_limit.blockSignals(False)
        self._update_optimize_buttons()
        self._update_accuracy_buttons()
        self._update_script_buttons()
        self._update_translate_api_ui()
        if saved_enh:
            self._enhance_decoding = True
            self._update_enhance_buttons()
            # Quietly re-verify on startup without popping up an error toast.
            self._start_enhance_check(quiet=True)

    def _save_local_settings(self) -> None:
        sp = self._settings_path()
        try:
            sp.parent.mkdir(parents=True, exist_ok=True)
            sp.write_text(
                json.dumps(
                    {
                        "enhance_decoding": self._enhance_decoding,
                        "use_gpu_det": self._ocr_use_gpu_det,
                        "use_gpu_rec": self._ocr_use_gpu_rec,
                        "optimize_mode": self._optimize_mode,
                        "optimize_profile": self._optimize_profile,
                        "accuracy_mode": self._accuracy_mode,
                        "script_mode": self._script_mode.value,
                        "translation_provider": self._tr_provider.value,
                        "translation_models": self._tr_models,
                        "translation_api_keys": self._tr_keys,
                        "translation_verified_sigs": self._tr_verified_sigs,
                        "translation_available_models": self._tr_available_models,
                        "editor_max_undo": self._editor_max_undo,
                        "max_ram_mb": self._max_ram_mb,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
        except Exception:
            pass

    def _on_editor_max_undo_changed(self, value: int) -> None:
        self._editor_max_undo = max(5, min(200, int(value)))
        self._editor_tab.set_max_undo(self._editor_max_undo)
        self._save_local_settings()

    def _on_max_ram_changed(self, value: int) -> None:
        clamped = clamp_ram_budget_mb(int(value))
        if clamped != value:
            self._spin_ram_limit.blockSignals(True)
            self._spin_ram_limit.setValue(clamped)
            self._spin_ram_limit.blockSignals(False)
        self._max_ram_mb = clamped
        self._save_local_settings()

    def _set_accuracy_mode(self, mode: str) -> None:
        if mode in ("fast", "balanced", "accurate"):
            self._accuracy_mode = mode
            self._update_accuracy_buttons()
            self._save_local_settings()

    def _update_accuracy_buttons(self) -> None:
        mapping = {
            "fast": self._btn_acc_fast,
            "balanced": self._btn_acc_balanced,
            "accurate": self._btn_acc_accurate,
        }
        for key, btn in mapping.items():
            btn.setObjectName("SegBtnActive" if key == self._accuracy_mode else "SegBtn")
            btn.setToolTip(self._t(f"acc_hint_{key}"))
            self._repolish(btn)
        tip = self._t(f"acc_hint_{self._accuracy_mode}")
        self._accuracy_lbl.setToolTip(tip)
        self._acc_track.setToolTip(tip)

    def _set_script_mode(self, mode: ScriptMode) -> None:
        self._script_mode = mode
        self._update_script_buttons()
        self._save_local_settings()

    def _update_script_buttons(self) -> None:
        mapping = {
            ScriptMode.AUTO: self._btn_script_auto,
            ScriptMode.SIMPLIFIED: self._btn_script_simp,
            ScriptMode.TRADITIONAL: self._btn_script_trad,
        }
        tip = self._t("script_mode_hint")
        for key, btn in mapping.items():
            btn.setObjectName("SegBtnActive" if key == self._script_mode else "SegBtn")
            btn.setToolTip(tip)
            self._repolish(btn)
        self._script_lbl.setToolTip(tip)
        self._script_track.setToolTip(tip)

    def _set_optimize_mode(self, enabled: bool) -> None:
        self._optimize_mode = bool(enabled)
        self._update_optimize_buttons()
        self._save_local_settings()

    def _set_optimize_profile(self, profile: str) -> None:
        if profile in ("eco", "balanced", "turbo"):
            self._optimize_profile = profile
            self._update_optimize_buttons()
            self._save_local_settings()

    def _update_optimize_buttons(self) -> None:
        if self._optimize_mode:
            self._btn_opt_on.setObjectName("SegBtnActive")
            self._btn_opt_off.setObjectName("SegBtn")
        else:
            self._btn_opt_off.setObjectName("SegBtnActive")
            self._btn_opt_on.setObjectName("SegBtn")
        self._repolish(self._btn_opt_off)
        self._repolish(self._btn_opt_on)
        self._opt_profile_track.setVisible(self._optimize_mode)

        mapping = {
            "eco": self._btn_opt_eco,
            "balanced": self._btn_opt_balanced,
            "turbo": self._btn_opt_turbo,
        }
        for key, btn in mapping.items():
            btn.setObjectName("SegBtnActive" if key == self._optimize_profile else "SegBtn")
            btn.setToolTip(self._t(f"opt_hint_{key}"))
            self._repolish(btn)
        tip = (
            self._t(f"opt_hint_{self._optimize_profile}")
            if self._optimize_mode
            else self._t("optimize_mode_hint")
        )
        self._optimize_lbl.setToolTip(tip)
        self._opt_track.setToolTip(tip)
        self._opt_profile_track.setToolTip(tip)

    def _start_enhance_check(self, *, quiet: bool = False) -> None:
        if self._enhance_worker is not None and self._enhance_worker.isRunning():
            return
        self._enhance_check_quiet = quiet
        self._enhance_status_lbl.setText("")
        self._enhance_spinner.start()
        self._btn_enhance_on.setEnabled(False)
        self._btn_enhance_off.setEnabled(False)

        self._enhance_worker = _EnhanceCheckWorker(self)
        self._enhance_worker.result.connect(self._on_enhance_check_done)
        self._enhance_worker.start()

    def _set_enhance_decoding(self, enabled: bool) -> None:
        if not enabled:
            self._enhance_decoding = False
            self._enhance_last_label = ""
            self._enhance_last_detail = ""
            self._enhance_spinner.stop()
            self._enhance_status_lbl.setText("")
            self._enhance_status_lbl.setToolTip("")
            tip = self._t("enhance_decoding_hint")
            self._enhance_lbl.setToolTip(tip)
            self._enhance_track.setToolTip(tip)
            self._update_enhance_buttons()
            self._save_local_settings()
            return

        # Run isolated GPU decode + OCR health check with spinning ring indicator
        self._start_enhance_check(quiet=False)

    def _on_enhance_check_done(self, diag: EnhanceDiagnostics) -> None:
        self._enhance_spinner.stop()
        self._btn_enhance_on.setEnabled(True)
        self._btn_enhance_off.setEnabled(True)
        self._ocr_use_gpu_det = diag.use_gpu_det
        self._ocr_use_gpu_rec = diag.use_gpu_rec
        self._enhance_last_detail = diag.detail
        if diag.ok:
            self._enhance_decoding = True
            self._enhance_last_label = diag.accel_label
            tip = f"{self._t('enhance_decoding_active', backend=diag.accel_label)}\n{diag.detail}"
            self._enhance_status_lbl.setText("✔️")
            self._enhance_status_lbl.setToolTip(tip)
            self._enhance_lbl.setToolTip(tip)
            self._enhance_track.setToolTip(tip)
        else:
            self._enhance_decoding = False
            self._enhance_last_label = ""
            self._enhance_status_lbl.setText("✖️")
            self._enhance_status_lbl.setToolTip(diag.detail)
            self._enhance_lbl.setToolTip(diag.detail)
            self._enhance_track.setToolTip(diag.detail)
            if not self._enhance_check_quiet:
                self._toast.show_error(diag.detail)
        self._update_enhance_buttons()
        self._save_local_settings()

    def _update_enhance_buttons(self) -> None:
        if self._enhance_decoding:
            self._btn_enhance_on.setObjectName("SegBtnActive")
            self._btn_enhance_off.setObjectName("SegBtn")
        else:
            self._btn_enhance_off.setObjectName("SegBtnActive")
            self._btn_enhance_on.setObjectName("SegBtn")
        self._repolish(self._btn_enhance_off)
        self._repolish(self._btn_enhance_on)

    def _set_theme(self, theme: str) -> None:
        if theme != self._theme:
            self._theme = theme
            self._apply_theme()

    def _style_lang_popup(self) -> None:
        """Force the QComboBox dropdown popup list to match the active theme on Linux/Qt6."""
        p = _THEMES[self._theme]
        view = self._lang_combo.view()
        if view is not None:
            view.setAutoFillBackground(True)
            view.setStyleSheet(
                f"QListView {{ background-color: {p['card']}; color: {p['text']}; "
                f"border: 1px solid {p['border']}; outline: none; padding: 4px; }}"
                f"QListView::item {{ background-color: {p['card']}; color: {p['text']}; "
                f"padding: 6px 10px; min-height: 22px; }}"
                f"QListView::item:hover, QListView::item:selected {{ "
                f"background-color: {p['elev_hover']}; color: {p['text']}; }}"
            )
            parent = view.parentWidget()
            if parent is not None:
                parent.setStyleSheet(
                    f"background-color: {p['card']}; border: 1px solid {p['border']};"
                )

    def _apply_theme(self) -> None:
        app = QApplication.instance()
        if app is not None:
            app.setStyleSheet(_build_stylesheet(self._theme))
        p = _THEMES[self._theme]
        self._roi_canvas.set_theme(self._theme == "dark")
        self._table.set_theme(self._theme == "dark")
        self._toast.set_theme(self._theme)
        self._editor_tab.set_theme_tokens(p)
        self._style_lang_popup()

        # Update segmented appearance buttons inside Settings popover
        if self._theme == "dark":
            self._btn_theme_dark.setObjectName("SegBtnActive")
            self._btn_theme_light.setObjectName("SegBtn")
        else:
            self._btn_theme_light.setObjectName("SegBtnActive")
            self._btn_theme_dark.setObjectName("SegBtn")
        self._repolish(self._btn_theme_dark)
        self._repolish(self._btn_theme_light)
        self._update_enhance_buttons()

        # Crisp monochrome vector icons
        self._video_icon_lbl.setPixmap(_make_vector_icon("video", p["text_2"], 20).pixmap(20, 20))
        self._review_icon_lbl.setPixmap(
            _make_vector_icon("subtitles", p["text_2"], 20).pixmap(20, 20)
        )
        self._tr_icon_lbl.setPixmap(
            _make_vector_icon("subtitles", p["text_2"], 20).pixmap(20, 20)
        )
        self._inspect_icon_lbl.setPixmap(_make_vector_icon("search", p["text_2"], 20).pixmap(20, 20))
        self._tr_inspect_icon_lbl.setPixmap(
            _make_vector_icon("search", p["text_2"], 20).pixmap(20, 20)
        )
        self._scrub_play_lbl.setPixmap(_make_vector_icon("play", p["muted"], 14).pixmap(14, 14))
        self._btn_reset.setIcon(_make_vector_icon("reset", p["text_2"], 14))
        self._btn_session.setIcon(_make_vector_icon("folder", p["text"], 15))
        self._btn_session.setIconSize(QSize(15, 15))
        self._btn_session.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self._btn_settings.setIcon(_make_vector_icon("settings", p["text"], 15))
        self._btn_settings.setIconSize(QSize(15, 15))
        self._btn_settings.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
        self._btn_export.setIcon(_make_vector_icon("export", p["text"], 14))
        self._btn_export.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self._btn_tr_export.setIcon(_make_vector_icon("export", p["text"], 14))
        self._btn_tr_export.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self._refresh_table()
        self._refresh_translate_table()

    def _apply_translations(self) -> None:
        self.setWindowTitle(self._t("app_title"))
        self._brand_lbl.setText(self._t("brand"))
        self._nav_extract_btn.setText(f"1  {self._t('tab_extract')}")
        self._nav_review_btn.setText(f"2  {self._t('tab_review')}")
        self._nav_translate_btn.setText(f"3  {self._t('tab_translate')}")
        self._nav_editor_btn.setText(f"4  {self._t('tab_editor')}".replace("&", "&&"))
        self._btn_session.setText(f" {self._t('session_btn')}")
        self._act_open_session.setText(self._t("open_session"))
        self._act_save_session.setText(self._t("save_session"))
        self._btn_settings.setText("")
        self._btn_settings.setToolTip(self._t("settings_btn"))

        # Settings popover (minimal labels; details live in hover tooltips)
        self._sec_general_lbl.setText(self._t("settings_sec_general"))
        self._sec_extraction_lbl.setText(self._t("settings_sec_extraction"))
        self._appearance_lbl.setText(self._t("appearance_label"))
        self._btn_theme_dark.setText(self._t("theme_dark"))
        self._btn_theme_light.setText(self._t("theme_light"))
        self._lang_title_lbl.setText(self._t("language_label"))
        self._enhance_lbl.setText(self._t("enhance_decoding_label"))
        if self._enhance_decoding and self._enhance_last_label:
            enh_tip = self._t("enhance_decoding_active", backend=self._enhance_last_label)
            if self._enhance_last_detail:
                enh_tip = f"{enh_tip}\n{self._enhance_last_detail}"
        else:
            enh_tip = self._t("enhance_decoding_hint")
        self._enhance_lbl.setToolTip(enh_tip)
        self._enhance_track.setToolTip(enh_tip)
        self._btn_enhance_off.setText(self._t("enhance_off"))
        self._btn_enhance_on.setText(self._t("enhance_on"))
        self._optimize_lbl.setText(self._t("optimize_mode_label"))
        self._btn_opt_off.setText(self._t("enhance_off"))
        self._btn_opt_on.setText(self._t("enhance_on"))
        self._btn_opt_eco.setText(self._t("opt_eco"))
        self._btn_opt_balanced.setText(self._t("opt_balanced"))
        self._btn_opt_turbo.setText(self._t("opt_turbo"))
        self._update_optimize_buttons()
        self._accuracy_lbl.setText(self._t("accuracy_mode_label"))
        self._btn_acc_fast.setText(self._t("acc_fast"))
        self._btn_acc_balanced.setText(self._t("acc_balanced"))
        self._btn_acc_accurate.setText(self._t("acc_accurate"))
        self._update_accuracy_buttons()
        self._script_lbl.setText(self._t("script_mode_label"))
        self._btn_script_auto.setText(self._t("script_auto"))
        self._btn_script_simp.setText(self._t("script_simp"))
        self._btn_script_trad.setText(self._t("script_trad"))
        self._update_script_buttons()
        self._sec_editor_lbl.setText(self._t("settings_sec_editor"))
        self._ram_limit_lbl.setText(self._t("ram_limit_label"))
        ram_tip = self._t(
            "ram_limit_hint",
            max_cap=self._max_ram_cap_mb,
            total=self._total_phys_ram_mb,
        )
        self._ram_limit_lbl.setToolTip(ram_tip)
        self._spin_ram_limit.setToolTip(ram_tip)
        self._max_undo_lbl.setText(self._t("ed_max_undo_label"))
        self._max_undo_lbl.setToolTip(self._t("ed_max_undo_hint"))
        self._spin_max_undo.setToolTip(self._t("ed_max_undo_hint"))

        # Extract screen
        self._extract_title_lbl.setText(self._t("extract_title"))
        self._extract_sub_lbl.setText(self._t("extract_subtitle"))
        self._preview_title_lbl.setText(self._t("video_preview_title"))
        if not self._video_path:
            self._preview_file_lbl.setText(self._t("no_file_selected"))
        self._empty_video_title.setText(self._t("no_video_loaded"))
        self._empty_video_hint.setText(self._t("empty_video_hint"))
        self._btn_open_video.setText(self._t("open_video"))
        self._btn_reset.setText(self._t("reset_region"))
        self._setup_title_lbl.setText(self._t("setup_title"))
        self._step1_title.setText(self._t("step1_title"))
        self._step1_desc.setText(self._t("step1_desc"))
        self._step2_title.setText(self._t("step2_title"))
        self._step2_desc.setText(self._t("step2_desc"))
        self._settings_sec_lbl.setText(self._t("settings_section"))
        self._fps_lbl.setText(self._t("sampling_rate"))
        self._fps_unit_lbl.setText(self._t("fps_unit"))
        self._sens_lbl.setText(self._t("sensitivity"))
        self._rec_lang_lbl.setText(self._t("recognition_lang"))
        self._rec_lang_val_lbl.setText(self._t("recognition_lang_val"))
        self._btn_start.setText(f"▷  {self._t('start_extraction')}")
        self._btn_pause.setText(self._t("resume") if self._is_paused else self._t("pause"))
        self._btn_stop.setText(self._t("stop"))
        self._roi_canvas.set_texts("", self._t("roi_badge"))

        # Review screen
        self._review_title_lbl.setText(self._t("review_title"))
        self._review_sub_lbl.setText(self._t("review_subtitle"))
        self._btn_export.setText(f" {self._t('export_btn')}")
        self._act_export_srt.setText(self._t("export_srt"))
        self._act_export_txt.setText(self._t("export_txt"))
        self._act_txt_ts.setText(self._t("txt_timestamps"))
        self._subtitles_title_lbl.setText(self._t("subtitles_title"))
        self._subtitles_hint_lbl.setText(self._t("subtitles_drag_hint"))
        self._table.setToolTip(self._t("subtitles_drag_hint"))
        self._filter_all_btn.setText(self._t("filter_all"))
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
        self._empty_rev_title.setText(self._t("empty_review_title"))
        self._empty_rev_hint.setText(self._t("empty_review_hint"))
        self._btn_go_extract.setText(f"←  {self._t('go_to_extract')}")
        self._btn_undo_merge.setText(self._t("undo_merge"))
        self._btn_approve_all.setText(self._t("approve_all"))
        self._inspector_title_lbl.setText(self._t("inspector_title"))
        self._empty_ins_title.setText(self._t("empty_inspector_title"))
        self._empty_ins_hint.setText(self._t("empty_inspector_hint"))
        self._start_lbl.setText(self._t("start_label"))
        self._end_lbl.setText(self._t("end_label"))
        self._btn_approve_next.setText(self._t("approve_next").replace("&", "&&"))
        self._btn_save_edit.setText(self._t("save_edit"))
        self._btn_delete.setText(self._t("delete_btn"))
        self._btn_jump.setText(self._t("jump_frame"))

        # Translate screen
        self._tr_title_lbl.setText(self._t("translate_title"))
        self._btn_tr_run.setText(self._t("tr_translate_all"))
        self._btn_tr_stop.setText(self._t("tr_stop_btn"))
        self._btn_tr_export.setText(f" {self._t('export_btn')}")
        self._act_export_bilingual.setText(self._t("tr_export_bilingual_srt"))
        self._act_export_translated.setText(self._t("tr_export_translated_srt"))
        self._tr_list_title_lbl.setText(self._t("tr_approved_list_title"))
        self._tr_table.setHorizontalHeaderLabels(
            [self._t("tr_col_original"), self._t("tr_col_vietnamese")]
        )
        self._tr_empty_title.setText(self._t("tr_empty_title"))
        self._tr_empty_hint.setText(self._t("tr_empty_hint"))
        self._btn_go_review.setText(f"←  {self._t('tr_go_to_review')}")
        self._tr_ins_title_lbl.setText(self._t("inspector_title"))
        self._tr_empty_ins_title.setText(self._t("empty_inspector_title"))
        self._tr_empty_ins_hint.setText(self._t("empty_inspector_hint"))
        self._tr_orig_lbl.setText(self._t("tr_original_label"))
        self._tr_vi_lbl.setText(self._t("tr_vietnamese_label"))
        self._btn_tr_save.setText(self._t("save_edit"))
        self._btn_tr_jump.setText(self._t("jump_frame"))
        self._btn_tr_retranslate.setText(self._t("tr_retranslate_btn"))
        self._update_translate_api_ui()

        if self._active_tab == "extract":
            self._footer_right.setText(self._t("footer_extract_right"))
        elif self._active_tab == "translate":
            self._footer_right.setText(self._t("footer_translate_right"))
        elif self._active_tab == "editor":
            self._footer_right.setText(self._t("footer_editor_right"))
        else:
            self._footer_right.setText(self._t("footer_review_right"))
        self._update_footer_left()
        self._refresh_table()
        self._refresh_translate_table()

    def _update_footer_left(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        if self._last_done_stats is not None:
            s = self._last_done_stats
            flagged = sum(1 for seg in self._segments if seg.status == ReviewStatus.NEEDS_REVIEW)
            self._footer_left.setText(
                "•  "
                + self._t(
                    "done_status",
                    elapsed=f"{s.elapsed_sec:.1f}",
                    found=len(self._segments),
                    flagged=flagged,
                    skip=f"{s.skip_rate_pct:.0f}",
                )
            )
        elif self._active_tab == "review" and not self._segments:
            self._footer_left.setText(f"•  {self._t('status_no_subtitles')}")
        elif not self._video_path:
            self._footer_left.setText(f"•  {self._t('status_no_video')}")
        else:
            self._footer_left.setText(f"•  {Path(self._video_path).name}")

    def _update_approve_buttons(self) -> None:
        flagged = sum(1 for s in self._segments if s.status == ReviewStatus.NEEDS_REVIEW)
        self._btn_approve_all.setEnabled(flagged > 0)
        can_approve = False
        if self._selected_seg_idx is not None and 0 <= self._selected_seg_idx < len(self._segments):
            can_approve = (
                self._segments[self._selected_seg_idx].status == ReviewStatus.NEEDS_REVIEW
            )
        self._btn_approve_next.setEnabled(can_approve)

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
        if self._worker is not None and self._worker.isRunning():
            return
        try:
            info = inspect_video(path)
        except Exception as exc:
            QMessageBox.critical(self, self._t("dlg_video_error"), str(exc))
            return
        self._video_path = path
        self._video_info = info
        # Clear stale results from any previous video so exports never cross-contaminate.
        self._segments = []
        self._row_to_seg_idx = []
        self._selected_seg_idx = None
        self._tr_row_to_seg_idx = []
        self._tr_selected_seg_idx = None
        self._merge_undo_stack = []
        self._last_done_stats = None
        self._refresh_table()
        self._refresh_translate_table()
        dur = _format_duration_short(info.duration_ms)
        self._preview_file_lbl.setText(
            f"{Path(path).name} · {info.width}×{info.height} · {dur}"
        )
        self._preview_stack.setCurrentIndex(1)
        self._btn_start.setEnabled(True)
        self._scrub_slider.blockSignals(True)
        self._scrub_slider.setRange(0, max(1, info.duration_ms))
        preview_ms = min(info.duration_ms // 10, 10_000) if info.duration_ms else 0
        self._scrub_slider.setValue(preview_ms)
        self._scrub_slider.blockSignals(False)
        self._show_preview_at(preview_ms)
        self._update_footer_left()
        self._switch_tab("extract")

    def _on_scrub_change(self, value: int) -> None:
        if self._video_path:
            ms = int(value)
            self._scrub_time_lbl.setText(_format_duration_short(ms))
            self._scrub_pending_ms = ms
            if not self._scrub_timer.isActive():
                self._scrub_timer.start()

    def _flush_stage1_scrub(self) -> None:
        if self._scrub_pending_ms is not None:
            ms = self._scrub_pending_ms
            self._scrub_pending_ms = None
            self._show_preview_at(ms)

    def _show_preview_at(self, timestamp_ms: int) -> None:
        if not self._video_path:
            return
        self._scrub_time_lbl.setText(_format_duration_short(timestamp_ms))
        if self._preview_cap is None or self._preview_cap_path != self._video_path:
            if self._preview_cap is not None:
                self._preview_cap.release()
            self._preview_cap = cv2.VideoCapture(self._video_path)
            self._preview_cap_path = self._video_path
        frame = read_frame_with_cap(self._preview_cap, timestamp_ms)
        if frame is not None:
            self._roi_canvas.set_frame(frame)

    # ------------------------------------------------------------------ Extraction
    def _build_config(self) -> ExtractionConfig:
        return ExtractionConfig(
            sample_fps=max(0.5, min(5.0, self._fps_slider.value() * 0.5)),
            change_threshold=_sensitivity_to_threshold(self._sens_slider.value()),
            similarity_threshold=84.0,
            ambiguous_similarity_low=60.0,
            confidence_threshold=0.80,
            min_duration_ms=350,
            target_roi_height=128,
            enhance_contrast=False,
            binarize=False,
            script_mode=self._script_mode,
            roi=self._roi_canvas.roi,
            save_thumbnails=True,
            refine_timestamps=True,
            enhance_decoding=self._enhance_decoding,
            optimize_mode=self._optimize_mode,
            optimize_profile=self._optimize_profile,
            accuracy_mode=self._accuracy_mode,
            max_ram_mb=self._max_ram_mb,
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
        self._btn_start.setVisible(False)
        self._progress_bar.setVisible(True)
        self._progress_bar.setValue(0)
        self._run_ctrl_row.setVisible(True)
        self._btn_pause.setText(self._t("pause"))
        self._btn_stop.setEnabled(True)
        self._footer_left.setText(f"•  {self._t('loading_ocr')}")

        ocr_key = (
            config.script_mode,
            config.custom_rec_model_path,
            config.custom_rec_keys_path,
            config.enhance_decoding,
            self._ocr_use_gpu_det,
            self._ocr_use_gpu_rec,
        )
        if self._cached_ocr_engine is None or self._cached_ocr_key != ocr_key:
            self._cached_ocr_engine = RapidOCREngine(
                script_mode=config.script_mode,
                custom_rec_model_path=config.custom_rec_model_path,
                custom_rec_keys_path=config.custom_rec_keys_path,
                enhance_decoding=config.enhance_decoding,
                use_gpu_det=self._ocr_use_gpu_det,
                use_gpu_rec=self._ocr_use_gpu_rec,
            )
            self._cached_ocr_key = ocr_key

        self._worker = _ExtractWorker(
            self._video_path,
            config,
            self._stop_event,
            self._pause_event,
            ocr_engine=self._cached_ocr_engine,
            use_gpu_det=self._ocr_use_gpu_det,
            use_gpu_rec=self._ocr_use_gpu_rec,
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
        self._footer_left.setText(f"•  {self._t('stopping_status')}")

    def _on_progress(self, stats: ExtractionStats) -> None:
        if stats.stage == "verify" and stats.stage_total > 0:
            frac = min(1.0, stats.stage_curr / stats.stage_total)
            self._progress_bar.setValue(int(round(frac * 1000)))
            self._footer_left.setText(
                "•  "
                + self._t(
                    "verify_status",
                    curr=stats.stage_curr,
                    total=stats.stage_total,
                    calls=stats.pass2_calls,
                )
            )
            return
        if stats.stage == "refine" and stats.stage_total > 0:
            frac = min(1.0, stats.stage_curr / stats.stage_total)
            self._progress_bar.setValue(int(round(frac * 1000)))
            self._footer_left.setText(
                "•  "
                + self._t(
                    "refine_status",
                    curr=stats.stage_curr,
                    total=stats.stage_total,
                )
            )
            return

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
        ram_tag = (
            f" · RAM {stats.ram_used_mb}/{stats.ram_limit_mb}MB"
            if getattr(stats, "ram_used_mb", 0) > 0
            else ""
        )
        self._footer_left.setText(
            "•  "
            + self._t(
                "progress_status",
                curr=_format_duration_short(stats.current_ms),
                total=_format_duration_short(stats.total_duration_ms),
                ocr=stats.ocr_calls,
                skip=f"{stats.skip_rate_pct:.0f}",
                eta=eta_str,
            )
            + f" · Q:{stats.queue_depth} · {stats.accel_label}{ram_tag}"
        )

    def _finish_run_ui(self) -> None:
        self._run_ctrl_row.setVisible(False)
        self._progress_bar.setVisible(False)
        self._btn_start.setVisible(True)
        self._btn_start.setEnabled(bool(self._video_path))
        self._btn_stop.setEnabled(True)

    def _on_done(self, segments: list[SubtitleSegment], stats: ExtractionStats) -> None:
        self._finish_run_ui()
        for seg in segments:
            seg.status = _normalize_status(seg.status)
        self._segments = segments
        self._selected_seg_idx = None
        self._tr_selected_seg_idx = None
        self._merge_undo_stack = []
        self._last_done_stats = stats
        self._refresh_table()
        self._refresh_translate_table()
        self._update_footer_left()
        self._switch_tab("review")

    def _on_error(self, message: str) -> None:
        self._finish_run_ui()
        self._footer_left.setText(f"•  {self._t('error_status', message=message)}")
        QMessageBox.critical(self, self._t("dlg_extract_error"), message)

    # ------------------------------------------------------------------ Review & Inspector
    def _status_text(self, status: ReviewStatus) -> str:
        return (
            self._t("status_to_check")
            if _normalize_status(status) == ReviewStatus.NEEDS_REVIEW
            else self._t("status_approved")
        )

    def _refresh_table(self) -> None:
        prev_seg_idx = self._selected_seg_idx
        self._table.blockSignals(True)
        self._table.setRowCount(0)
        self._row_to_seg_idx = []

        p = _THEMES[self._theme]
        review_only = self._filter_mode == "check"
        total = len(self._segments)
        flagged = sum(1 for s in self._segments if s.status == ReviewStatus.NEEDS_REVIEW)
        approved = sum(
            1 for s in self._segments if _normalize_status(s.status) == ReviewStatus.APPROVED
        )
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
                bg_color = QColor(p["card"] if r % 2 == 0 else p["inner"])
                fg_color = QColor(p["text"])

            for col, text in enumerate(vals):
                item = QTableWidgetItem(text)
                item.setTextAlignment(
                    Qt.AlignmentFlag.AlignCenter
                    if col < 5
                    else (Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft)
                )
                item.setBackground(bg_color)
                item.setForeground(
                    QColor(p["green_fg"])
                    if seg.status == ReviewStatus.APPROVED and col == 4
                    else fg_color
                )
                self._table.setItem(r, col, item)

            if prev_seg_idx == idx:
                row_to_select = r

        self._table.blockSignals(False)
        self._table_stack.setCurrentIndex(1 if self._table.rowCount() > 0 else 0)
        if row_to_select is not None:
            self._table.selectRow(row_to_select)
        else:
            self._inspector_stack.setCurrentIndex(0)
        self._update_approve_buttons()
        self._update_undo_button()

    def _on_row_merge_requested(self, source_row: int, target_row: int) -> None:
        if source_row == target_row:
            return
        if not (
            0 <= source_row < len(self._row_to_seg_idx)
            and 0 <= target_row < len(self._row_to_seg_idx)
        ):
            return
        src_seg_idx = self._row_to_seg_idx[source_row]
        dst_seg_idx = self._row_to_seg_idx[target_row]
        if src_seg_idx == dst_seg_idx:
            return

        snapshot = (
            [dataclasses.replace(s, reasons=list(s.reasons)) for s in self._segments],
            self._selected_seg_idx,
        )
        self._merge_undo_stack.append(snapshot)
        if len(self._merge_undo_stack) > 20:
            self._merge_undo_stack.pop(0)

        updated, merged_idx = merge_two_segments(self._segments, src_seg_idx, dst_seg_idx)
        self._segments = updated
        self._finish_segment_list_update(merged_idx)

    def _undo_merge(self) -> None:
        if not self._merge_undo_stack:
            return
        prev_segments, prev_selected = self._merge_undo_stack.pop()
        self._segments = prev_segments
        self._finish_segment_list_update(prev_selected)

    def _finish_segment_list_update(self, selected_idx: int | None) -> None:
        self._selected_seg_idx = (
            selected_idx
            if selected_idx is not None and 0 <= selected_idx < len(self._segments)
            else None
        )
        self._refresh_table()
        if self._selected_seg_idx is not None and self._selected_seg_idx in self._row_to_seg_idx:
            self._load_segment_into_editor(self._selected_seg_idx)
        else:
            self._selected_seg_idx = None
            self._inspector_stack.setCurrentIndex(0)
        self._update_footer_left()

    def _update_undo_button(self) -> None:
        has_undo = bool(self._merge_undo_stack)
        self._btn_undo_merge.setVisible(has_undo)
        self._btn_undo_merge.setEnabled(has_undo)

    def _on_row_select(self) -> None:
        rows = self._table.selectionModel().selectedRows()
        if not rows:
            return
        r = rows[0].row()
        if 0 <= r < len(self._row_to_seg_idx):
            self._load_segment_into_editor(self._row_to_seg_idx[r])

    def _load_segment_into_editor(self, idx: int) -> None:
        self._selected_seg_idx = idx
        self._inspector_stack.setCurrentIndex(1)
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
                self._thumb_label.setPixmap(
                    pix.scaled(
                        380,
                        104,
                        Qt.AspectRatioMode.KeepAspectRatio,
                        Qt.TransformationMode.SmoothTransformation,
                    )
                )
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
            self._inspector_stack.setCurrentIndex(0)
            self._update_approve_buttons()
            return
        next_row = 0
        if idx in self._row_to_seg_idx:
            next_row = min(len(self._row_to_seg_idx) - 1, self._row_to_seg_idx.index(idx) + 1)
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
        self._inspector_stack.setCurrentIndex(0)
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
                self, self._t("dlg_approved_title"), self._t("dlg_approved_msg", count=count)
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
            try:
                export_srt(self._segments, out)
            except Exception as exc:
                QMessageBox.critical(self, self._t("dlg_extract_error"), str(exc))
                return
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
            try:
                export_txt(self._segments, out, include_timestamps=self._txt_include_ts)
            except Exception as exc:
                QMessageBox.critical(self, self._t("dlg_extract_error"), str(exc))
                return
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
            try:
                save_session(
                    out,
                    video_path=self._video_path,
                    config=self._build_config(),
                    segments=self._segments,
                    translation_meta={
                        "provider": self._tr_provider.value,
                        "model": self._current_tr_model(),
                    },
                    editor_state=self._editor_tab._project.export_state_dict(),
                )
            except Exception as exc:
                QMessageBox.critical(self, self._t("dlg_extract_error"), str(exc))
                return
            QMessageBox.information(
                self,
                self._t("dlg_saved_session_title"),
                self._t("dlg_saved_session_msg", path=out),
            )

    def _load_session(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        path, _ = QFileDialog.getOpenFileName(
            self, self._t("open_session"), "", "JSON Session (*.json);;All files (*.*)"
        )
        if not path:
            return
        try:
            video_path, config, segments, tr_meta, ed_state = load_session_full(path)
        except Exception as exc:
            QMessageBox.critical(self, self._t("dlg_load_error"), str(exc))
            return
        if video_path and os.path.exists(video_path):
            self._load_video_path(video_path)
        self._roi_canvas.set_roi(config.roi)
        # Restore extraction sliders and mode toggles from saved session config.
        fps_val = max(self._fps_slider.minimum(), min(self._fps_slider.maximum(), int(round(config.sample_fps * 2))))
        self._fps_slider.setValue(fps_val)
        self._optimize_mode = bool(config.optimize_mode)
        if config.optimize_profile in ("eco", "balanced", "turbo"):
            self._optimize_profile = config.optimize_profile
        self._update_optimize_buttons()
        if config.accuracy_mode in ("fast", "balanced", "accurate"):
            self._accuracy_mode = config.accuracy_mode
        self._update_accuracy_buttons()
        self._script_mode = config.script_mode
        self._update_script_buttons()
        cleaned = []
        for s in segments:
            if s.status == ReviewStatus.IGNORED:
                continue
            s.status = _normalize_status(s.status)
            cleaned.append(s)
        self._selected_seg_idx = None
        self._merge_undo_stack = []
        self._segments = cleaned
        self._tr_selected_seg_idx = None
        if isinstance(tr_meta, dict):
            prov_val = tr_meta.get("provider")
            if isinstance(prov_val, str):
                try:
                    self._tr_provider = TranslationProvider(prov_val)
                except ValueError:
                    pass
            model_val = tr_meta.get("model")
            if isinstance(model_val, str) and model_val.strip():
                self._tr_models[self._tr_provider.value] = model_val.strip()

        self._refresh_table()
        self._refresh_translate_table()
        self._update_translate_api_ui()
        self._sync_editor_session()
        if ed_state:
            self._editor_tab._project.apply_state_dict(ed_state)
            self._editor_tab._refresh_asset_list()
            self._editor_tab._sync_mask_controls()
            self._editor_tab._timeline.update()

        has_translations = any((s.translated_text or "").strip() for s in self._segments)
        if has_translations and self._has_verified_translation_api():
            self._switch_tab("translate")
        else:
            self._switch_tab("review")

    # ------------------------------------------------------------------ Translate Screen (Approved Only)
    def _current_tr_model(self) -> str:
        spec = PROVIDER_SPECS[self._tr_provider]
        return self._tr_models.get(self._tr_provider.value, spec.default_model) or spec.default_model

    def _current_tr_key(self) -> str:
        return self._tr_keys.get(self._tr_provider.value, "").strip()

    def _has_verified_translation_api(self) -> bool:
        key = self._current_tr_key()
        if not key:
            return False
        models = self._tr_available_models.get(self._tr_provider.value, [])
        if not models:
            return False
        sig = api_key_signature(self._tr_provider, key)
        return self._tr_verified_sigs.get(self._tr_provider.value) == sig

    def _update_translate_api_ui(self) -> None:
        ok = self._has_verified_translation_api()
        spec = PROVIDER_SPECS[self._tr_provider]
        if ok:
            self._btn_tr_settings.setText(
                self._t("tr_api_settings_ok", provider=spec.short_name)
            )
            self._btn_tr_settings.setStyleSheet(
                f"color: { _THEMES[self._theme]['green_fg'] };"
            )
        else:
            self._btn_tr_settings.setText(self._t("tr_api_settings_locked"))
            self._btn_tr_settings.setStyleSheet(
                f"color: { _THEMES[self._theme]['amber_fg'] };"
            )
        running = self._tr_worker is not None and self._tr_worker.isRunning()
        has_rows = bool(self._tr_row_to_seg_idx)
        self._btn_tr_run.setEnabled(ok and has_rows and not running)
        self._btn_tr_missing.setEnabled(ok and has_rows and not running)
        self._btn_tr_retranslate.setEnabled(
            ok and self._tr_selected_seg_idx is not None and not running
        )

    def _on_translate_settings_changed(
        self,
        prov: TranslationProvider,
        models: dict[str, str],
        keys: dict[str, str],
        verified_sigs: dict[str, str],
        available_models: dict[str, list[str]],
    ) -> None:
        self._tr_provider = prov
        self._tr_models = dict(models)
        self._tr_keys = dict(keys)
        self._tr_verified_sigs = dict(verified_sigs)
        self._tr_available_models = {k: list(v) for k, v in available_models.items()}
        self._update_translate_api_ui()
        self._save_local_settings()

    def _on_translate_toast(self, ok: bool, message: str) -> None:
        if ok:
            self._toast.show_success(message)
        else:
            self._toast.show_error(message)

    def _open_translate_settings(self, *, gate_mode: bool = False) -> int:
        dlg = TranslateSettingsDialog(
            t_fn=self._t,
            theme_tokens=_THEMES[self._theme],
            is_dark=(self._theme == "dark"),
            active_provider=self._tr_provider,
            models_by_provider=self._tr_models,
            keys_by_provider=self._tr_keys,
            verified_sigs=self._tr_verified_sigs,
            available_models_by_provider=self._tr_available_models,
            gate_mode=gate_mode,
            on_state_changed=self._on_translate_settings_changed,
            on_toast=self._on_translate_toast,
            parent=self,
        )
        res = dlg.exec()
        self._update_translate_api_ui()
        return res

    def _refresh_translate_table(self) -> None:
        prev_seg_idx = self._tr_selected_seg_idx
        self._tr_table.blockSignals(True)
        self._tr_table.setRowCount(0)
        self._tr_row_to_seg_idx = []

        p = _THEMES[self._theme]
        approved_indices: list[int] = []
        unapproved_count = 0
        for idx, seg in enumerate(self._segments):
            status = _normalize_status(seg.status)
            if status == ReviewStatus.APPROVED and seg.text.strip():
                approved_indices.append(idx)
            elif status == ReviewStatus.NEEDS_REVIEW and seg.text.strip():
                unapproved_count += 1

        row_to_select: int | None = None
        translated_cnt = 0
        for idx in approved_indices:
            seg = self._segments[idx]
            r = self._tr_table.rowCount()
            self._tr_table.insertRow(r)
            self._tr_row_to_seg_idx.append(idx)

            zh_txt = seg.text.replace("\n", " / ")
            vi_raw = seg.translated_text.strip()
            if vi_raw:
                translated_cnt += 1
            vi_txt = vi_raw.replace("\n", " / ") if vi_raw else "—"

            bg = QColor(p["card"] if r % 2 == 0 else p["inner"])
            zh_item = QTableWidgetItem(zh_txt)
            zh_item.setBackground(bg)
            zh_item.setForeground(QColor(p["text"]))
            vi_item = QTableWidgetItem(vi_txt)
            vi_item.setBackground(bg)
            vi_item.setForeground(QColor(p["text"] if vi_raw else p["muted"]))
            self._tr_table.setItem(r, 0, zh_item)
            self._tr_table.setItem(r, 1, vi_item)

            if prev_seg_idx == idx:
                row_to_select = r

        self._tr_table.blockSignals(False)
        total_app = len(approved_indices)
        missing_cnt = total_app - translated_cnt
        self._tr_table_stack.setCurrentIndex(1 if total_app > 0 else 0)
        if total_app > 0:
            self._tr_sub_lbl.setText(
                self._t("translate_sub_counts", approved=total_app, hidden=unapproved_count)
            )
        else:
            self._tr_sub_lbl.setText(self._t("translate_sub_empty"))
        self._tr_counts_lbl.setText(
            self._t("tr_counts_label", total=total_app, translated=translated_cnt)
        )
        self._btn_tr_missing.setText(self._t("tr_translate_missing", count=missing_cnt))
        self._btn_tr_missing.setVisible(translated_cnt > 0 and missing_cnt > 0)
        self._btn_tr_export.setEnabled(total_app > 0)

        if row_to_select is not None:
            self._tr_table.selectRow(row_to_select)
            self._load_tr_segment_into_editor(prev_seg_idx)
        else:
            self._tr_selected_seg_idx = None
            self._tr_ins_stack.setCurrentIndex(0)
        self._update_translate_api_ui()

    def _on_tr_row_select(self) -> None:
        rows = self._tr_table.selectionModel().selectedRows()
        if not rows:
            return
        r = rows[0].row()
        if 0 <= r < len(self._tr_row_to_seg_idx):
            self._load_tr_segment_into_editor(self._tr_row_to_seg_idx[r])

    def _load_tr_segment_into_editor(self, idx: int) -> None:
        if not (0 <= idx < len(self._segments)):
            return
        self._tr_selected_seg_idx = idx
        self._tr_ins_stack.setCurrentIndex(1)
        seg = self._segments[idx]
        self._tr_edit_zh.setPlainText(seg.text)
        self._tr_edit_vi.setPlainText(seg.translated_text)
        if seg.thumbnail_path and os.path.exists(seg.thumbnail_path):
            pix = QPixmap(seg.thumbnail_path)
            if not pix.isNull():
                self._tr_thumb_label.setPixmap(
                    pix.scaled(
                        380,
                        104,
                        Qt.AspectRatioMode.KeepAspectRatio,
                        Qt.TransformationMode.SmoothTransformation,
                    )
                )
                self._update_translate_api_ui()
                return
        self._tr_thumb_label.clear()
        self._tr_thumb_label.setText(self._t("thumb_missing"))
        self._update_translate_api_ui()

    def _tr_save_current(self) -> None:
        if self._tr_selected_seg_idx is None or not (
            0 <= self._tr_selected_seg_idx < len(self._segments)
        ):
            return
        seg = self._segments[self._tr_selected_seg_idx]
        zh = self._tr_edit_zh.toPlainText().strip()
        if zh:
            seg.text = zh
        seg.translated_text = self._tr_edit_vi.toPlainText().strip()
        self._refresh_table()
        self._refresh_translate_table()
        self._toast.show_success(self._t("tr_saved_msg"))

    def _tr_jump_to_frame(self) -> None:
        if self._tr_selected_seg_idx is None or not self._video_path:
            return
        seg = self._segments[self._tr_selected_seg_idx]
        self._switch_tab("extract")
        self._scrub_slider.setValue(seg.start_ms)
        self._show_preview_at(seg.start_ms)

    def _build_translation_config(self) -> TranslationConfig:
        return TranslationConfig(
            provider=self._tr_provider,
            model=self._current_tr_model(),
            api_key=self._current_tr_key(),
        )

    def _ensure_translate_ready(self) -> bool:
        if self._has_verified_translation_api():
            return True
        res = self._open_translate_settings(gate_mode=True)
        return res == QDialog.DialogCode.Accepted and self._has_verified_translation_api()

    def _start_batch_translate(self, *, untranslated_only: bool) -> None:
        if self._tr_worker is not None and self._tr_worker.isRunning():
            return
        if not self._ensure_translate_ready():
            return
        if not self._tr_row_to_seg_idx:
            return

        self._tr_stop_event.clear()
        self._tr_progress_wrap.setVisible(True)
        self._tr_progress_bar.setValue(0)
        self._tr_progress_lbl.setText(
            self._t("tr_progress_batch", batch=1, total_batches=1, done=0, total=len(self._tr_row_to_seg_idx))
        )
        self._btn_tr_run.setVisible(False)
        self._btn_tr_missing.setVisible(False)
        self._btn_tr_stop.setVisible(True)

        self._tr_worker = TranslateWorker(
            self._segments,
            self._build_translation_config(),
            self._tr_stop_event,
            target_indices=list(self._tr_row_to_seg_idx),
            untranslated_only=untranslated_only,
            parent=self,
        )
        self._tr_worker.progress.connect(self._on_tr_progress)
        self._tr_worker.finished_batch.connect(self._on_tr_batch_done)
        self._tr_worker.failed.connect(self._on_tr_error)
        self._tr_worker.start()
        self._update_translate_api_ui()

    def _tr_retranslate_current(self) -> None:
        if self._tr_selected_seg_idx is None:
            return
        if self._tr_worker is not None and self._tr_worker.isRunning():
            return
        if not self._ensure_translate_ready():
            return
        idx = self._tr_selected_seg_idx
        self._segments[idx].text = self._tr_edit_zh.toPlainText().strip() or self._segments[idx].text
        self._tr_stop_event.clear()
        self._btn_tr_retranslate.setEnabled(False)
        self._tr_worker = TranslateWorker(
            self._segments,
            self._build_translation_config(),
            self._tr_stop_event,
            single_index=idx,
            parent=self,
        )
        self._tr_worker.finished_single.connect(self._on_tr_single_done)
        self._tr_worker.failed.connect(self._on_tr_error)
        self._tr_worker.start()

    def _stop_translation(self) -> None:
        self._tr_stop_event.set()
        self._btn_tr_stop.setEnabled(False)

    def _on_tr_progress(self, prog: TranslationProgress) -> None:
        frac = min(1.0, prog.done / max(1, prog.total))
        self._tr_progress_bar.setValue(int(round(frac * 1000)))
        self._tr_progress_lbl.setText(
            self._t(
                "tr_progress_batch",
                batch=prog.batch_idx,
                total_batches=prog.total_batches,
                done=prog.done,
                total=prog.total,
            )
        )
        self._refresh_translate_table()

    def _finish_tr_ui(self) -> None:
        self._btn_tr_stop.setVisible(False)
        self._btn_tr_stop.setEnabled(True)
        self._btn_tr_run.setVisible(True)
        self._tr_progress_wrap.setVisible(False)
        self._update_translate_api_ui()

    def _on_tr_batch_done(self, summary: TranslationSummary) -> None:
        self._finish_tr_ui()
        self._refresh_translate_table()
        if summary.aborted_reason and summary.aborted_reason != "Cancelled":
            self._toast.show_error(summary.aborted_reason)
        else:
            self._toast.show_success(
                self._t(
                    "tr_done_msg",
                    count=summary.translated_count,
                    total=summary.total_targeted,
                )
            )

    def _on_tr_single_done(self, idx: int, _vi: str) -> None:
        self._finish_tr_ui()
        self._refresh_translate_table()
        if self._tr_selected_seg_idx == idx:
            self._load_tr_segment_into_editor(idx)
        self._toast.show_success(self._t("tr_retranslated_msg", index=idx + 1))

    def _on_tr_error(self, message: str) -> None:
        self._finish_tr_ui()
        self._toast.show_error(message)

    def _export_translated_srt(self, mode: SrtExportMode) -> None:
        approved_segs = [
            self._segments[i] for i in self._tr_row_to_seg_idx if 0 <= i < len(self._segments)
        ]
        if not approved_segs:
            QMessageBox.information(
                self, self._t("dlg_nothing_export_title"), self._t("tr_empty_hint")
            )
            return
        if not any(s.translated_text.strip() for s in approved_segs):
            ans = QMessageBox.question(
                self,
                self._t("dlg_nothing_export_title"),
                self._t("tr_no_translated_warn"),
            )
            if ans != QMessageBox.StandardButton.Yes:
                return
        suffix = "_bilingual.srt" if mode == SrtExportMode.BILINGUAL else "_vi.srt"
        default_name = (
            Path(self._video_path).stem + suffix
            if self._video_path
            else f"subtitles{suffix}"
        )
        title = (
            self._t("tr_export_bilingual_srt")
            if mode == SrtExportMode.BILINGUAL
            else self._t("tr_export_translated_srt")
        )
        out, _ = QFileDialog.getSaveFileName(
            self, title, default_name, "SRT Subtitles (*.srt);;All files (*.*)"
        )
        if out:
            try:
                export_srt(approved_segs, out, mode=mode)
            except Exception as exc:
                QMessageBox.critical(self, self._t("dlg_extract_error"), str(exc))
                return
            QMessageBox.information(
                self, self._t("dlg_exported_title"), self._t("dlg_exported_srt_msg", path=out)
            )

    def closeEvent(self, event) -> None:
        self._pause_event.clear()
        self._stop_event.set()
        self._tr_stop_event.set()
        if self._worker is not None and self._worker.isRunning():
            self._worker.wait(3000)
        if self._enhance_worker is not None and self._enhance_worker.isRunning():
            self._enhance_worker.wait(3000)
        if self._tr_worker is not None and self._tr_worker.isRunning():
            self._tr_worker.wait(3000)
        self._editor_tab.cleanup()
        if self._preview_cap is not None:
            self._preview_cap.release()
            self._preview_cap = None
        event.accept()


def main() -> None:
    app = QApplication(sys.argv)
    # Fusion style guarantees identical QSS rendering across Linux & Windows
    # (prevents Breeze/KDE from stripping background fills on borderless buttons)
    app.setStyle("Fusion")
    app.setFont(QFont(_FONT_FAMILY, _scaled_size(12), QFont.Weight.Bold))
    win = HardSubApp()
    win.show()
    sys.exit(app.exec())
