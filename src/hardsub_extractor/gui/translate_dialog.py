"""Translation API Gate/Settings & Glossary modal scoped to the Translate tab."""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import Any

from PySide6.QtCore import QEvent, QObject, QPointF, QRectF, Qt, QThread, Signal
from PySide6.QtGui import QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ..models import SubtitleSegment, TranslationProvider
from ..translator import (
    PROVIDER_SPECS,
    ApiVerificationResult,
    TranslationConfig,
    api_key_signature,
    load_glossary,
    save_glossary,
    translate_segments,
    translate_single_segment,
    verify_api_key,
)

_PROVIDER_SHORT_NAMES: dict[TranslationProvider, str] = {
    TranslationProvider.GEMINI: "Gemini",
    TranslationProvider.OPENAI: "ChatGPT",
    TranslationProvider.DEEPSEEK: "DeepSeek",
    TranslationProvider.OPENROUTER: "OpenRouter",
}


def _make_lucide_icon(kind: str, color_hex: str, size: int = 16) -> QIcon:
    """Render a crisp 1.5px stroke Lucide-style vector icon."""
    pm = QPixmap(size, size)
    pm.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pm)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    pen = QPen(QColor(color_hex), 1.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
    painter.setPen(pen)
    painter.setBrush(Qt.BrushStyle.NoBrush)
    s = size / 24.0
    if kind == "close":
        painter.drawLine(QPointF(18 * s, 6 * s), QPointF(6 * s, 18 * s))
        painter.drawLine(QPointF(6 * s, 6 * s), QPointF(18 * s, 18 * s))
    elif kind == "check":
        path = QPainterPath()
        path.moveTo(20 * s, 6 * s)
        path.lineTo(9 * s, 17 * s)
        path.lineTo(4 * s, 12 * s)
        painter.drawPath(path)
    elif kind == "eye":
        path = QPainterPath()
        path.moveTo(2 * s, 12 * s)
        path.cubicTo(4.8 * s, 6.8 * s, 8.2 * s, 5 * s, 12 * s, 5 * s)
        path.cubicTo(15.8 * s, 5 * s, 19.2 * s, 6.8 * s, 22 * s, 12 * s)
        path.cubicTo(19.2 * s, 17.2 * s, 15.8 * s, 19 * s, 12 * s, 19 * s)
        path.cubicTo(8.2 * s, 19 * s, 4.8 * s, 17.2 * s, 2 * s, 12 * s)
        painter.drawPath(path)
        painter.drawEllipse(QRectF(9 * s, 9 * s, 6 * s, 6 * s))
    elif kind == "eye_off":
        path = QPainterPath()
        path.moveTo(2 * s, 12 * s)
        path.cubicTo(4.8 * s, 6.8 * s, 8.2 * s, 5 * s, 12 * s, 5 * s)
        path.cubicTo(15.8 * s, 5 * s, 19.2 * s, 6.8 * s, 22 * s, 12 * s)
        path.cubicTo(19.2 * s, 17.2 * s, 15.8 * s, 19 * s, 12 * s, 19 * s)
        path.cubicTo(8.2 * s, 19 * s, 4.8 * s, 17.2 * s, 2 * s, 12 * s)
        painter.drawPath(path)
        painter.drawLine(QPointF(4 * s, 4 * s), QPointF(20 * s, 20 * s))
    elif kind == "info":
        painter.drawEllipse(QRectF(3 * s, 3 * s, 18 * s, 18 * s))
        painter.drawLine(QPointF(12 * s, 11 * s), QPointF(12 * s, 16 * s))
        painter.drawPoint(QPointF(12 * s, 8 * s))
    painter.end()
    return QIcon(pm)


class VerifyApiWorker(QThread):
    """Background worker to test an AI provider API key & fetch allowed models."""

    result = Signal(object)

    def __init__(
        self,
        provider: TranslationProvider,
        api_key: str,
        model: str,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._provider = provider
        self._api_key = api_key
        self._model = model

    def run(self) -> None:
        res = verify_api_key(self._provider, self._api_key, self._model)
        self.result.emit(res)


class TranslateWorker(QThread):
    """Background worker for batch or single-line Chinese -> Vietnamese translation."""

    progress = Signal(object)
    finished_batch = Signal(object)
    finished_single = Signal(int, str)
    failed = Signal(str)

    def __init__(
        self,
        segments: list[SubtitleSegment],
        config: TranslationConfig,
        stop_event: threading.Event,
        *,
        target_indices: list[int] | None = None,
        untranslated_only: bool = False,
        single_index: int | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._segments = segments
        self._config = config
        self._stop_event = stop_event
        self._target_indices = target_indices
        self._untranslated_only = untranslated_only
        self._single_index = single_index

    def run(self) -> None:
        try:
            if self._single_index is not None:
                vi = translate_single_segment(self._segments, self._single_index, self._config)
                if not vi:
                    self.failed.emit("API returned an empty translation for this line.")
                    return
                self.finished_single.emit(self._single_index, vi)
                return

            summary = translate_segments(
                self._segments,
                self._config,
                target_indices=self._target_indices,
                untranslated_only=self._untranslated_only,
                progress_cb=lambda p: self.progress.emit(p),
                stop_event=self._stop_event,
            )
            self.finished_batch.emit(summary)
        except Exception as exc:
            self.failed.emit(str(exc))


class TranslateSettingsDialog(QDialog):
    """Modal popup for verify-first Translation API setup, allowed-model selection, and Glossary.

    When `gate_mode=True`, the user must verify an API key before continuing into
    the Translate workspace; closing cancels back to Review.
    """

    def __init__(
        self,
        *,
        t_fn: Callable[..., str],
        theme_tokens: dict[str, str],
        is_dark: bool,
        active_provider: TranslationProvider,
        models_by_provider: dict[str, str],
        keys_by_provider: dict[str, str],
        verified_sigs: dict[str, str],
        available_models_by_provider: dict[str, list[str]] | None = None,
        gate_mode: bool = False,
        on_state_changed: Callable[
            [
                TranslationProvider,
                dict[str, str],
                dict[str, str],
                dict[str, str],
                dict[str, list[str]],
            ],
            None,
        ]
        | None = None,
        on_toast: Callable[[bool, str], None] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._t = t_fn
        self._p = theme_tokens
        self._is_dark = is_dark
        self._provider = active_provider
        self._models = dict(models_by_provider)
        self._keys = dict(keys_by_provider)
        self._verified_sigs = dict(verified_sigs)
        self._available_models: dict[str, list[str]] = {
            k: list(v) for k, v in (available_models_by_provider or {}).items()
        }
        self._gate_mode = gate_mode
        self._on_state_changed = on_state_changed
        self._on_toast = on_toast
        self._verify_worker: VerifyApiWorker | None = None

        self.setObjectName("TranslateSettingsDialog")
        self.setModal(True)
        self.setFixedWidth(640)
        self.setWindowTitle(
            self._t("tr_gate_title") if gate_mode else self._t("tr_settings_title")
        )
        self._build_ui()
        self._select_provider(self._provider, load_inputs=True)
        self._load_glossary_rows()
        self._update_gate_controls()

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:  # noqa: N802
        if obj is getattr(self, "_key_edit", None) and event.type() in (
            QEvent.Type.FocusIn,
            QEvent.Type.FocusOut,
        ):
            self._key_wrap.setProperty("focused", event.type() == QEvent.Type.FocusIn)
            self._repolish(self._key_wrap)
        return super().eventFilter(obj, event)

    def _divider(self) -> QFrame:
        d = QFrame()
        d.setObjectName("CardHeaderDivider")
        d.setFixedHeight(1)
        return d

    def _repolish(self, widget: QWidget) -> None:
        widget.style().unpolish(widget)
        widget.style().polish(widget)

    def _build_ui(self) -> None:
        p = self._p
        err_fg = p.get("red_fg", "#e5484d")
        recessed = p["bg"]
        border_strong = p["elev_hover"] if self._is_dark else p["border"]
        self.setStyleSheet(
            f"QDialog#TranslateSettingsDialog {{ background-color: {p['card']}; color: {p['text']}; "
            f"border: 1px solid {p['border']}; border-radius: 14px; }}"
            f"QDialog#TranslateSettingsDialog QStackedWidget, "
            f"QDialog#TranslateSettingsDialog QWidget#TransparentPane {{ background: transparent; border: none; }}"
            f"QDialog#TranslateSettingsDialog QFrame#SegTrack {{ background-color: {recessed}; "
            f"border: 1px solid {p['border']}; border-radius: 10px; }}"
            f"QDialog#TranslateSettingsDialog QFrame#StatusCard {{ background-color: {recessed}; "
            f"border: 1px solid {p['border']}; border-radius: 10px; }}"
            f"QDialog#TranslateSettingsDialog QFrame#KeyInputWrap {{ background-color: {recessed}; "
            f"border: 1px solid {border_strong}; border-radius: 8px; }}"
            f"QDialog#TranslateSettingsDialog QFrame#KeyInputWrap[focused=\"true\"] {{ border-color: {p['accent']}; }}"
            f"QDialog#TranslateSettingsDialog QLabel {{ background: transparent; border: none; }}"
            f"QDialog#TranslateSettingsDialog QLabel#CardTitle {{ font-size: 16px; font-weight: 500; color: {p['text']}; }}"
            f"QDialog#TranslateSettingsDialog QLabel#Muted {{ font-size: 13px; font-weight: 400; color: {p['text_2']}; }}"
            f"QDialog#TranslateSettingsDialog QLabel#FooterNote {{ font-size: 12px; font-weight: 400; color: {p['muted']}; }}"
            f"QDialog#TranslateSettingsDialog QLabel#FieldLabel {{ font-size: 13px; font-weight: 400; color: {p['text_2']}; }}"
            f"QDialog#TranslateSettingsDialog QLabel#StatusTitle {{ font-size: 13px; font-weight: 500; color: {p['text']}; }}"
            f"QDialog#TranslateSettingsDialog QLabel#StatusDetail {{ font-size: 12px; font-weight: 400; color: {p['text_2']}; }}"
            f"QDialog#TranslateSettingsDialog QLabel#StatusMeta {{ font-family: \"JetBrains Mono\", \"Cascadia Mono\", \"Consolas\", monospace; "
            f"font-size: 12px; font-weight: 400; color: {p['muted']}; }}"
            f"QDialog#TranslateSettingsDialog QPushButton {{ border-radius: 8px; padding: 0px 16px; font-size: 13px; font-weight: 500; "
            f"background-color: {p['elev']}; color: {p['text']}; border: 1px solid {border_strong}; }}"
            f"QDialog#TranslateSettingsDialog QPushButton:hover {{ background-color: {p['elev_hover']}; }}"
            f"QDialog#TranslateSettingsDialog QPushButton#SegBtn {{ background: transparent; border: none; border-radius: 6px; "
            f"padding: 0px 12px; color: {p['text_2']}; font-size: 13px; font-weight: 500; }}"
            f"QDialog#TranslateSettingsDialog QPushButton#SegBtn:hover {{ color: {p['text']}; background: transparent; }}"
            f"QDialog#TranslateSettingsDialog QPushButton#SegBtnActive {{ background-color: {p['seg_sel']}; border: none; border-radius: 6px; "
            f"padding: 0px 12px; color: {p['text']}; font-size: 13px; font-weight: 500; }}"
            f"QDialog#TranslateSettingsDialog QPushButton#GhostBtn {{ background: transparent; color: {p['text_2']}; "
            f"border: 1px solid {p['border']}; border-radius: 8px; padding: 0px 16px; font-size: 13px; font-weight: 500; }}"
            f"QDialog#TranslateSettingsDialog QPushButton#GhostBtn:hover {{ background-color: {p['elev']}; color: {p['text']}; }}"
            f"QDialog#TranslateSettingsDialog QToolButton#EyeBtn, QDialog#TranslateSettingsDialog QToolButton#CloseBtn {{ "
            f"background: transparent; border: none; border-radius: 6px; padding: 0px; min-height: 0px; }}"
            f"QDialog#TranslateSettingsDialog QToolButton#EyeBtn:hover, QDialog#TranslateSettingsDialog QToolButton#CloseBtn:hover {{ "
            f"background-color: {p['elev']}; }}"
            f"QDialog#TranslateSettingsDialog QPushButton#Danger {{ background: transparent; color: {err_fg}; "
            f"border: 1px solid {p['border']}; border-radius: 8px; padding: 0px 16px; }}"
            f"QDialog#TranslateSettingsDialog QPushButton#Danger:hover {{ background-color: {p['elev']}; }}"
            f"QDialog#TranslateSettingsDialog QPushButton#Primary {{ background-color: {p['primary_bg']}; color: {p['primary_fg']}; "
            f"border: 1px solid {p['primary_bg']}; border-radius: 8px; padding: 0px 16px; font-size: 13px; font-weight: 500; }}"
            f"QDialog#TranslateSettingsDialog QPushButton#Primary:hover {{ background-color: {p['primary_hover']}; border-color: {p['primary_hover']}; }}"
            f"QDialog#TranslateSettingsDialog QPushButton#Primary:disabled {{ background-color: {p['disabled_bg']}; "
            f"color: {p['disabled_fg']}; border-color: {p['border_soft']}; }}"
            f"QDialog#TranslateSettingsDialog QLineEdit {{ background-color: {recessed}; color: {p['text']}; "
            f"border: 1px solid {border_strong}; border-radius: 8px; padding: 0px 12px; font-size: 13px; }}"
            f"QDialog#TranslateSettingsDialog QLineEdit:focus {{ border-color: {p['accent']}; }}"
            f"QDialog#TranslateSettingsDialog QLineEdit#MonoKeyInput {{ background: transparent; border: none; padding: 0px 4px 0px 12px; "
            f"font-family: \"JetBrains Mono\", \"Cascadia Mono\", \"Consolas\", monospace; font-size: 12px; }}"
            f"QDialog#TranslateSettingsDialog QComboBox {{ background-color: {recessed}; color: {p['text']}; "
            f"border: 1px solid {border_strong}; border-radius: 8px; padding: 0px 32px 0px 16px; font-size: 13px; }}"
            f"QDialog#TranslateSettingsDialog QFrame#CardHeaderDivider {{ background-color: {p['border']}; border: none; }}"
            f"QDialog#TranslateSettingsDialog QComboBox:focus {{ border-color: {p['accent']}; }}"
            f"QDialog#TranslateSettingsDialog QComboBox:disabled {{ color: {p['muted']}; border-color: {p['border']}; }}"
            f"QDialog#TranslateSettingsDialog QComboBox QAbstractItemView {{ background-color: {p['card']}; color: {p['text']}; "
            f"border: 1px solid {p['border']}; border-radius: 8px; selection-background-color: {p['elev']}; padding: 4px; }}"
            f"QDialog#TranslateSettingsDialog QTableWidget {{ background-color: {recessed}; color: {p['text']}; "
            f"border: 1px solid {p['border']}; border-radius: 10px; gridline-color: {p['border_soft']}; }}"
        )
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # Header
        hdr = QHBoxLayout()
        hdr.setContentsMargins(24, 20, 20, 16)
        hdr.setSpacing(16)
        hdr_txt = QVBoxLayout()
        hdr_txt.setSpacing(4)
        title_lbl = QLabel(
            self._t("tr_gate_title") if self._gate_mode else self._t("tr_settings_title")
        )
        title_lbl.setObjectName("CardTitle")
        hdr_txt.addWidget(title_lbl)
        sub_lbl = QLabel(
            self._t("tr_gate_subtitle") if self._gate_mode else self._t("tr_settings_subtitle")
        )
        sub_lbl.setObjectName("Muted")
        sub_lbl.setWordWrap(True)
        hdr_txt.addWidget(sub_lbl)
        hdr.addLayout(hdr_txt, 1)

        self._btn_close_x = QToolButton()
        self._btn_close_x.setObjectName("CloseBtn")
        self._btn_close_x.setIcon(_make_lucide_icon("close", p["muted"], 16))
        self._btn_close_x.setFixedSize(32, 32)
        self._btn_close_x.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_close_x.clicked.connect(self.reject)
        hdr.addWidget(self._btn_close_x, 0, Qt.AlignmentFlag.AlignTop)
        root.addLayout(hdr)
        root.addWidget(self._divider())

        body = QVBoxLayout()
        body.setContentsMargins(24, 20, 24, 24)
        body.setSpacing(20)

        # Top sub-tabs: API connection | Glossary (N)
        tab_track = QFrame()
        tab_track.setObjectName("SegTrack")
        tl = QHBoxLayout(tab_track)
        tl.setContentsMargins(4, 4, 4, 4)
        tl.setSpacing(4)
        self._tab_api_btn = QPushButton(self._t("tr_tab_api").replace("&", "&&"))
        self._tab_api_btn.setObjectName("SegBtnActive")
        self._tab_api_btn.setFixedHeight(32)
        self._tab_api_btn.clicked.connect(lambda: self._switch_page(0))
        tl.addWidget(self._tab_api_btn, 1)
        self._tab_glossary_btn = QPushButton(self._t("tr_tab_glossary", count=0))
        self._tab_glossary_btn.setObjectName("SegBtn")
        self._tab_glossary_btn.setFixedHeight(32)
        self._tab_glossary_btn.clicked.connect(lambda: self._switch_page(1))
        tl.addWidget(self._tab_glossary_btn, 1)
        body.addWidget(tab_track)

        self._pages = QStackedWidget()

        # Page 0: Provider + API Key -> Verify -> Model Search & Select
        api_page = QWidget()
        api_page.setObjectName("TransparentPane")
        al = QVBoxLayout(api_page)
        al.setContentsMargins(0, 0, 0, 0)
        al.setSpacing(16)

        form_grid = QGridLayout()
        form_grid.setContentsMargins(0, 0, 0, 0)
        form_grid.setHorizontalSpacing(16)
        form_grid.setVerticalSpacing(12)
        form_grid.setColumnMinimumWidth(0, 112)
        form_grid.setColumnStretch(1, 1)

        p_lbl = QLabel(self._t("tr_provider_label"))
        p_lbl.setObjectName("FieldLabel")
        p_lbl.setFixedWidth(112)
        p_lbl.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        form_grid.addWidget(p_lbl, 0, 0)

        prov_track = QFrame()
        prov_track.setObjectName("SegTrack")
        pl = QHBoxLayout(prov_track)
        pl.setContentsMargins(4, 4, 4, 4)
        pl.setSpacing(4)
        self._prov_btns: dict[TranslationProvider, QPushButton] = {}
        for prov in (
            TranslationProvider.GEMINI,
            TranslationProvider.OPENAI,
            TranslationProvider.DEEPSEEK,
            TranslationProvider.OPENROUTER,
        ):
            btn = QPushButton(_PROVIDER_SHORT_NAMES[prov])
            btn.setObjectName("SegBtn")
            btn.setFixedHeight(32)
            btn.clicked.connect(lambda _=False, pr=prov: self._select_provider(pr, load_inputs=True))
            pl.addWidget(btn, 1)
            self._prov_btns[prov] = btn
        form_grid.addWidget(prov_track, 0, 1)

        # Step 1: API key input (with embedded eye toggle) + Verify
        k_lbl = QLabel(self._t("tr_key_label"))
        k_lbl.setObjectName("FieldLabel")
        k_lbl.setFixedWidth(112)
        k_lbl.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        form_grid.addWidget(k_lbl, 1, 0)

        key_box = QHBoxLayout()
        key_box.setSpacing(8)
        self._key_wrap = QFrame()
        self._key_wrap.setObjectName("KeyInputWrap")
        self._key_wrap.setFixedHeight(36)
        self._key_wrap.setProperty("focused", False)
        kw_l = QHBoxLayout(self._key_wrap)
        kw_l.setContentsMargins(0, 0, 4, 0)
        kw_l.setSpacing(4)

        self._key_edit = QLineEdit()
        self._key_edit.setObjectName("MonoKeyInput")
        self._key_edit.setFixedHeight(34)
        self._key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self._key_edit.setPlaceholderText(self._t("tr_key_placeholder"))
        self._key_edit.textChanged.connect(self._on_key_edited)
        self._key_edit.installEventFilter(self)
        kw_l.addWidget(self._key_edit, 1)

        self._btn_eye = QToolButton()
        self._btn_eye.setObjectName("EyeBtn")
        self._btn_eye.setIcon(_make_lucide_icon("eye", p["muted"], 16))
        self._btn_eye.setFixedSize(28, 28)
        self._btn_eye.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_eye.setToolTip("Show or hide key")
        self._btn_eye.clicked.connect(self._toggle_key_visibility)
        kw_l.addWidget(self._btn_eye, 0, Qt.AlignmentFlag.AlignVCenter)
        key_box.addWidget(self._key_wrap, 1)

        self._btn_verify = QPushButton(self._t("tr_verify_btn").replace("&", "&&"))
        self._btn_verify.setFixedHeight(36)
        self._btn_verify.clicked.connect(self._start_verify)
        key_box.addWidget(self._btn_verify)
        form_grid.addLayout(key_box, 1, 1)

        # Step 2: Model selector (locked until API verified; searchable when list is large)
        m_lbl = QLabel(self._t("tr_model_label"))
        m_lbl.setObjectName("FieldLabel")
        m_lbl.setFixedWidth(112)
        m_lbl.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        m_lbl.setContentsMargins(0, 8, 0, 0)
        form_grid.addWidget(m_lbl, 2, 0)

        m_col = QVBoxLayout()
        m_col.setSpacing(8)
        self._model_filter_edit = QLineEdit()
        self._model_filter_edit.setFixedHeight(36)
        self._model_filter_edit.textChanged.connect(self._on_model_filter_changed)
        self._model_filter_edit.setVisible(False)
        m_col.addWidget(self._model_filter_edit)

        self._model_combo = QComboBox()
        self._model_combo.setEditable(False)
        self._model_combo.setFixedHeight(36)
        self._model_combo.currentIndexChanged.connect(self._on_model_selected)
        m_col.addWidget(self._model_combo)
        form_grid.addLayout(m_col, 2, 1)

        al.addLayout(form_grid)

        # Quiet Studio Cue Status Card
        self._verify_banner = QFrame()
        self._verify_banner.setObjectName("StatusCard")
        vb_row = QHBoxLayout(self._verify_banner)
        vb_row.setContentsMargins(16, 12, 16, 12)
        vb_row.setSpacing(12)

        self._cue_dot = QFrame()
        self._cue_dot.setFixedSize(8, 8)
        vb_row.addWidget(self._cue_dot, 0, Qt.AlignmentFlag.AlignVCenter)

        vb_l = QVBoxLayout()
        vb_l.setSpacing(2)
        self._verify_title = QLabel()
        self._verify_title.setObjectName("StatusTitle")
        self._verify_title.setWordWrap(True)
        vb_l.addWidget(self._verify_title)
        self._verify_detail = QLabel()
        self._verify_detail.setObjectName("StatusDetail")
        self._verify_detail.setWordWrap(True)
        vb_l.addWidget(self._verify_detail)
        vb_row.addLayout(vb_l, 1)

        self._verify_meta = QLabel()
        self._verify_meta.setObjectName("StatusMeta")
        self._verify_meta.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        vb_row.addWidget(self._verify_meta, 0, Qt.AlignmentFlag.AlignVCenter)
        al.addWidget(self._verify_banner)
        al.addStretch(1)
        al.addWidget(self._divider())

        # Footer
        f_row = QHBoxLayout()
        f_row.setContentsMargins(0, 0, 0, 0)
        f_row.setSpacing(8)

        self._lock_icon = QLabel()
        self._lock_icon.setFixedSize(16, 16)
        f_row.addWidget(self._lock_icon, 0, Qt.AlignmentFlag.AlignVCenter)

        self._lock_badge = QLabel()
        self._lock_badge.setObjectName("FooterNote")
        self._lock_badge.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self._lock_badge.setFixedHeight(36)
        f_row.addWidget(self._lock_badge, 1)

        if self._gate_mode:
            self._btn_back_review = QPushButton(self._t("tr_back_review_btn"))
            self._btn_back_review.setObjectName("GhostBtn")
            self._btn_back_review.setFixedHeight(36)
            self._btn_back_review.clicked.connect(self.reject)
            f_row.addWidget(self._btn_back_review)

        self._btn_continue = QPushButton(
            self._t("tr_continue_btn") if self._gate_mode else self._t("save_edit")
        )
        self._btn_continue.setObjectName("Primary")
        self._btn_continue.setFixedHeight(36)
        if not self._gate_mode:
            self._btn_continue.setMinimumWidth(84)
        self._btn_continue.clicked.connect(self._on_continue_clicked)
        f_row.addWidget(self._btn_continue)

        al.addLayout(f_row)

        self._pages.addWidget(api_page)

        # Page 1: Glossary
        gl_page = QWidget()
        gl_page.setObjectName("TransparentPane")
        gl = QVBoxLayout(gl_page)
        gl.setContentsMargins(0, 0, 0, 0)
        gl.setSpacing(16)

        gl_hint = QLabel(self._t("tr_glossary_hint"))
        gl_hint.setObjectName("Muted")
        gl_hint.setWordWrap(True)
        gl.addWidget(gl_hint)

        self._glossary_table = QTableWidget(0, 2)
        self._glossary_table.setHorizontalHeaderLabels(
            [self._t("tr_glossary_zh"), self._t("tr_glossary_vi")]
        )
        self._glossary_table.verticalHeader().setVisible(False)
        self._glossary_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._glossary_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self._glossary_table.setMinimumHeight(210)
        g_hdr = self._glossary_table.horizontalHeader()
        g_hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        g_hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        gl.addWidget(self._glossary_table, 1)
        gl.addWidget(self._divider())

        gl_btns = QHBoxLayout()
        gl_btns.setContentsMargins(0, 0, 0, 0)
        gl_btns.setSpacing(8)
        btn_add = QPushButton(self._t("tr_glossary_add"))
        btn_add.setFixedHeight(36)
        btn_add.clicked.connect(self._add_glossary_row)
        gl_btns.addWidget(btn_add)
        btn_del = QPushButton(self._t("tr_glossary_del"))
        btn_del.setObjectName("GhostBtn")
        btn_del.setFixedHeight(36)
        btn_del.clicked.connect(self._delete_glossary_row)
        gl_btns.addWidget(btn_del)
        gl_btns.addStretch(1)
        btn_save_gl = QPushButton(self._t("tr_glossary_save"))
        btn_save_gl.setObjectName("Primary")
        btn_save_gl.setFixedHeight(36)
        btn_save_gl.clicked.connect(self._save_glossary_rows)
        gl_btns.addWidget(btn_save_gl)
        gl.addLayout(gl_btns)

        self._pages.addWidget(gl_page)
        body.addWidget(self._pages, 1)
        root.addLayout(body, 1)

    def _switch_page(self, idx: int) -> None:
        self._pages.setCurrentIndex(idx)
        self._tab_api_btn.setObjectName("SegBtnActive" if idx == 0 else "SegBtn")
        self._tab_glossary_btn.setObjectName("SegBtnActive" if idx == 1 else "SegBtn")
        self._repolish(self._tab_api_btn)
        self._repolish(self._tab_glossary_btn)

    def _select_provider(self, prov: TranslationProvider, *, load_inputs: bool) -> None:
        self._provider = prov
        for p_key, btn in self._prov_btns.items():
            btn.setObjectName("SegBtnActive" if p_key == prov else "SegBtn")
            self._repolish(btn)
        if load_inputs:
            self._key_edit.blockSignals(True)
            self._key_edit.setText(self._keys.get(prov.value, ""))
            self._key_edit.blockSignals(False)
            self._model_filter_edit.blockSignals(True)
            self._model_filter_edit.clear()
            self._model_filter_edit.blockSignals(False)
        self._refresh_model_dropdown()
        self._sync_banner_to_current_state()
        self._update_gate_controls()

    def _toggle_key_visibility(self) -> None:
        is_pw = self._key_edit.echoMode() == QLineEdit.EchoMode.Password
        self._key_edit.setEchoMode(
            QLineEdit.EchoMode.Normal if is_pw else QLineEdit.EchoMode.Password
        )
        self._btn_eye.setIcon(
            _make_lucide_icon("eye_off" if is_pw else "eye", self._p["muted"], 16)
        )

    def _current_key(self) -> str:
        return self._key_edit.text().strip()

    def _current_models_list(self) -> list[str]:
        return list(self._available_models.get(self._provider.value, []))

    def _current_model(self) -> str:
        data = self._model_combo.currentData()
        if isinstance(data, str) and data.strip():
            return data.strip()
        saved = self._models.get(self._provider.value, "").strip()
        models = self._current_models_list()
        if saved and saved in models:
            return saved
        return models[0] if models else ""

    def is_current_verified(self) -> bool:
        key = self._current_key()
        if not key:
            return False
        models = self._current_models_list()
        if not models:
            return False
        sig = api_key_signature(self._provider, key)
        return self._verified_sigs.get(self._provider.value) == sig

    def _refresh_model_dropdown(self) -> None:
        verified = self.is_current_verified()
        models = self._current_models_list()
        rec_set = set(PROVIDER_SPECS[self._provider].preset_models)

        self._model_combo.blockSignals(True)
        self._model_combo.clear()

        if not verified or not models:
            self._model_combo.addItem(self._t("tr_model_locked"), "")
            self._model_combo.setEnabled(False)
            self._model_filter_edit.setVisible(False)
            self._model_combo.blockSignals(False)
            return

        query = self._model_filter_edit.text().strip().lower()
        filtered = [m for m in models if not query or query in m.lower()] if query else models
        for m in filtered:
            label = f"{m} (Recommended)" if m in rec_set else m
            self._model_combo.addItem(label, m)

        self._model_combo.setEnabled(bool(filtered))
        show_search = len(models) > 10
        self._model_filter_edit.setVisible(show_search)
        if show_search:
            self._model_filter_edit.setPlaceholderText(
                self._t("tr_model_filter", total=len(models), shown=len(filtered))
            )

        saved = self._models.get(self._provider.value, "").strip()
        idx = self._model_combo.findData(saved) if saved else -1
        if idx >= 0:
            self._model_combo.setCurrentIndex(idx)
        elif filtered:
            self._model_combo.setCurrentIndex(0)
            if not saved or saved not in models:
                self._models[self._provider.value] = filtered[0]

        self._model_combo.blockSignals(False)

    def _on_model_filter_changed(self, _text: str) -> None:
        self._refresh_model_dropdown()

    def _on_model_selected(self, _index: int) -> None:
        model_id = self._model_combo.currentData()
        if isinstance(model_id, str) and model_id.strip():
            self._models[self._provider.value] = model_id.strip()
            self._sync_banner_to_current_state()
            if self._on_state_changed is not None:
                self._on_state_changed(
                    self._provider,
                    self._models,
                    self._keys,
                    self._verified_sigs,
                    self._available_models,
                )

    def _on_key_edited(self, _text: str) -> None:
        self._keys[self._provider.value] = self._current_key()
        self._verified_sigs.pop(self._provider.value, None)
        self._available_models.pop(self._provider.value, None)
        self._refresh_model_dropdown()
        self._sync_banner_to_current_state()
        self._update_gate_controls()

    def _set_banner(self, kind: str, title: str, detail: str, meta: str = "") -> None:
        p = self._p
        if kind == "ok":
            dot_col = p["green_fg"]
        elif kind == "err":
            dot_col = p.get("red_fg", "#e5484d")
        else:
            dot_col = p["accent"]
        self._cue_dot.setStyleSheet(
            f"background-color: {dot_col}; border: none; border-radius: 4px;"
        )
        self._verify_title.setText(title)
        self._verify_detail.setText(detail)
        self._verify_meta.setText(meta)

    def _sync_banner_to_current_state(self) -> None:
        if self.is_current_verified():
            short = _PROVIDER_SHORT_NAMES[self._provider]
            models = self._current_models_list()
            chosen = self._current_model()
            self._set_banner(
                "ok",
                f"{short} · {chosen}",
                self._t("tr_unlock_badge"),
                f"{len(models)} models",
            )
        else:
            self._set_banner(
                "idle",
                self._t("tr_verify_idle_title"),
                self._t("tr_verify_idle_detail"),
                "Locked",
            )

    def _update_gate_controls(self) -> None:
        ok = self.is_current_verified()
        self._lock_icon.setPixmap(
            _make_lucide_icon("check" if ok else "info", self._p["muted"], 16).pixmap(16, 16)
        )
        self._lock_badge.setText(
            self._t("tr_footer_verified") if ok else self._t("tr_lock_badge")
        )
        self._btn_continue.setEnabled(ok if self._gate_mode else True)

    def _start_verify(self) -> None:
        if self._verify_worker is not None and self._verify_worker.isRunning():
            return
        key = self._current_key()
        preferred = self._models.get(self._provider.value, "")
        self._keys[self._provider.value] = key
        self._btn_verify.setEnabled(False)
        self._set_banner(
            "idle",
            self._t("tr_verifying"),
            PROVIDER_SPECS[self._provider].display_name,
            "Checking",
        )

        self._verify_worker = VerifyApiWorker(self._provider, key, preferred, self)
        self._verify_worker.result.connect(self._on_verify_done)
        self._verify_worker.start()

    def _on_verify_done(self, res: ApiVerificationResult) -> None:
        self._btn_verify.setEnabled(True)
        spec = PROVIDER_SPECS[res.provider]
        if res.ok and res.available_models:
            self._keys[res.provider.value] = self._current_key()
            self._available_models[res.provider.value] = list(res.available_models)
            self._models[res.provider.value] = res.model
            self._verified_sigs[res.provider.value] = api_key_signature(
                res.provider, self._current_key()
            )
            self._model_filter_edit.blockSignals(True)
            self._model_filter_edit.clear()
            self._model_filter_edit.blockSignals(False)
            self._refresh_model_dropdown()
            self._set_banner(
                "ok",
                f"{_PROVIDER_SHORT_NAMES[res.provider]} · {res.model}",
                res.detail,
                f"{len(res.available_models)} models",
            )
            if self._on_toast is not None:
                self._on_toast(
                    True,
                    self._t(
                        "tr_verify_ok_toast",
                        provider=spec.display_name,
                        count=len(res.available_models),
                        ms=res.latency_ms,
                    ),
                )
        else:
            self._verified_sigs.pop(res.provider.value, None)
            self._available_models.pop(res.provider.value, None)
            self._refresh_model_dropdown()
            self._set_banner(
                "err",
                f"{_PROVIDER_SHORT_NAMES[res.provider]} rejected the key",
                res.detail,
                "0 models",
            )
            if self._on_toast is not None:
                self._on_toast(False, self._t("tr_verify_fail_toast", detail=res.detail))

        self._update_gate_controls()
        if self._on_state_changed is not None:
            self._on_state_changed(
                self._provider,
                self._models,
                self._keys,
                self._verified_sigs,
                self._available_models,
            )

    def _on_continue_clicked(self) -> None:
        if self._gate_mode and not self.is_current_verified():
            return
        if self.is_current_verified():
            self._models[self._provider.value] = self._current_model()
        self._keys[self._provider.value] = self._current_key()
        if self._on_state_changed is not None:
            self._on_state_changed(
                self._provider,
                self._models,
                self._keys,
                self._verified_sigs,
                self._available_models,
            )
        self.accept()

    # ------------------------------------------------------------------ Glossary
    def _load_glossary_rows(self) -> None:
        glossary = load_glossary()
        self._glossary_table.setRowCount(0)
        for zh, vi in glossary.items():
            self._append_glossary_row(zh, vi)
        self._tab_glossary_btn.setText(self._t("tr_tab_glossary", count=len(glossary)))

    def _append_glossary_row(self, zh: str = "", vi: str = "") -> None:
        r = self._glossary_table.rowCount()
        self._glossary_table.insertRow(r)
        self._glossary_table.setItem(r, 0, QTableWidgetItem(zh))
        self._glossary_table.setItem(r, 1, QTableWidgetItem(vi))

    def _add_glossary_row(self) -> None:
        self._append_glossary_row("", "")
        row = self._glossary_table.rowCount() - 1
        self._glossary_table.selectRow(row)
        item = self._glossary_table.item(row, 0)
        if item is not None:
            self._glossary_table.editItem(item)

    def _delete_glossary_row(self) -> None:
        rows = self._glossary_table.selectionModel().selectedRows()
        for idx in sorted((r.row() for r in rows), reverse=True):
            self._glossary_table.removeRow(idx)

    def _save_glossary_rows(self) -> None:
        out: dict[str, str] = {}
        for r in range(self._glossary_table.rowCount()):
            zh_item = self._glossary_table.item(r, 0)
            vi_item = self._glossary_table.item(r, 1)
            zh = zh_item.text().strip() if zh_item else ""
            vi = vi_item.text().strip() if vi_item else ""
            if zh and vi:
                out[zh] = vi
        save_glossary(out)
        self._tab_glossary_btn.setText(self._t("tr_tab_glossary", count=len(out)))
        if self._on_toast is not None:
            self._on_toast(True, self._t("tr_glossary_saved_toast", count=len(out)))

    def closeEvent(self, event: Any) -> None:
        if self._verify_worker is not None and self._verify_worker.isRunning():
            self._verify_worker.wait(2000)
        super().closeEvent(event)
