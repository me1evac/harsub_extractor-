"""Translation API Gate/Settings & Glossary modal scoped to the Translate tab."""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import Any

from PySide6.QtCore import Qt, QThread, Signal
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

        self.setModal(True)
        self.setFixedWidth(640)
        self.setWindowTitle(
            self._t("tr_gate_title") if gate_mode else self._t("tr_settings_title")
        )
        self._build_ui()
        self._select_provider(self._provider, load_inputs=True)
        self._load_glossary_rows()
        self._update_gate_controls()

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
        save_fg = "#ffffff" if self._is_dark else p["text"]
        self.setStyleSheet(
            f"QDialog {{ background-color: {p['card']}; color: {p['text']}; "
            f"border: 1px solid {p['border']}; border-radius: 0px; }}"
            f"QWidget#TransparentPane {{ background: transparent; }}"
            f"QFrame, QFrame#SegTrack {{ border-radius: 0px; }}"
            f"QPushButton, QPushButton#Danger "
            f"{{ border-radius: 0px; padding: 6px 14px; text-align: center; }}"
            f"QPushButton#SegBtn, QPushButton#SegBtnActive "
            f"{{ border-radius: 0px; padding: 4px 6px; text-align: center; }}"
            f"QPushButton#GhostBtn "
            f"{{ border-radius: 0px; padding: 0px; text-align: center; }}"
            f"QPushButton#Primary {{ background-color: transparent; color: {save_fg}; "
            f"border: 1px solid {p['border']}; border-radius: 0px; "
            f"padding: 6px 14px; text-align: center; }}"
            f"QPushButton#Primary:hover {{ background-color: {p['elev']}; }}"
            f"QPushButton#Primary:disabled {{ background-color: transparent; "
            f"color: {p['disabled_fg']}; border-color: {p['border_soft']}; }}"
            f"QLineEdit, QComboBox, QComboBox QAbstractItemView, QTableWidget "
            f"{{ border-radius: 0px; }}"
        )
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # Header
        hdr = QHBoxLayout()
        hdr.setContentsMargins(18, 14, 16, 12)
        hdr_txt = QVBoxLayout()
        hdr_txt.setSpacing(2)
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

        self._btn_close_x = QPushButton("×")
        self._btn_close_x.setObjectName("GhostBtn")
        self._btn_close_x.setFixedSize(28, 28)
        self._btn_close_x.clicked.connect(self.reject)
        self._btn_close_x.setVisible(not self._gate_mode)
        hdr.addWidget(self._btn_close_x, 0, Qt.AlignmentFlag.AlignTop)
        root.addLayout(hdr)
        root.addWidget(self._divider())

        body = QVBoxLayout()
        body.setContentsMargins(26, 14, 26, 13)
        body.setSpacing(12)

        # Top sub-tabs: API Keys & Verify | Glossary
        tab_track = QFrame()
        tab_track.setObjectName("SegTrack")
        tl = QHBoxLayout(tab_track)
        tl.setContentsMargins(3, 3, 3, 3)
        tl.setSpacing(4)
        self._tab_api_btn = QPushButton(self._t("tr_tab_api").replace("&", "&&"))
        self._tab_api_btn.setObjectName("SegBtnActive")
        self._tab_api_btn.setFixedHeight(30)
        self._tab_api_btn.clicked.connect(lambda: self._switch_page(0))
        tl.addWidget(self._tab_api_btn, 1)
        self._tab_glossary_btn = QPushButton(self._t("tr_tab_glossary", count=0))
        self._tab_glossary_btn.setObjectName("SegBtn")
        self._tab_glossary_btn.setFixedHeight(30)
        self._tab_glossary_btn.clicked.connect(lambda: self._switch_page(1))
        tl.addWidget(self._tab_glossary_btn, 1)
        body.addWidget(tab_track)

        self._pages = QStackedWidget()

        # Page 0: Step 1 (Provider + API Key -> Verify) -> Step 2 (Allowed Model Search & Select)
        api_page = QWidget()
        api_page.setObjectName("TransparentPane")
        al = QVBoxLayout(api_page)
        al.setContentsMargins(8, 6, 8, 0)
        al.setSpacing(12)

        # Centered 2-column form grid nudged gently toward the middle
        form_grid = QGridLayout()
        form_grid.setContentsMargins(0, 0, 0, 0)
        form_grid.setHorizontalSpacing(14)
        form_grid.setVerticalSpacing(12)
        form_grid.setColumnMinimumWidth(0, 136)
        form_grid.setColumnStretch(1, 1)

        p_lbl = QLabel(self._t("tr_provider_label"))
        p_lbl.setWordWrap(True)
        p_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        form_grid.addWidget(p_lbl, 0, 0, Qt.AlignmentFlag.AlignCenter)

        prov_track = QFrame()
        prov_track.setObjectName("SegTrack")
        pl = QHBoxLayout(prov_track)
        pl.setContentsMargins(3, 3, 3, 3)
        pl.setSpacing(3)
        self._prov_btns: dict[TranslationProvider, QPushButton] = {}
        for prov in (
            TranslationProvider.GEMINI,
            TranslationProvider.OPENAI,
            TranslationProvider.DEEPSEEK,
            TranslationProvider.OPENROUTER,
        ):
            btn = QPushButton(PROVIDER_SPECS[prov].display_name)
            btn.setObjectName("SegBtn")
            btn.setFixedHeight(28)
            btn.clicked.connect(lambda _=False, pr=prov: self._select_provider(pr, load_inputs=True))
            pl.addWidget(btn, 1)
            self._prov_btns[prov] = btn
        form_grid.addWidget(prov_track, 0, 1)

        # Step 1: API key row + Verify
        k_lbl = QLabel(self._t("tr_key_label"))
        k_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        form_grid.addWidget(k_lbl, 1, 0, Qt.AlignmentFlag.AlignCenter)

        key_box = QHBoxLayout()
        key_box.setSpacing(6)
        self._key_edit = QLineEdit()
        self._key_edit.setFixedHeight(32)
        self._key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self._key_edit.setPlaceholderText(self._t("tr_key_placeholder"))
        self._key_edit.textChanged.connect(self._on_key_edited)
        key_box.addWidget(self._key_edit, 1)

        self._btn_eye = QPushButton("Show")
        self._btn_eye.setFixedHeight(32)
        self._btn_eye.clicked.connect(self._toggle_key_visibility)
        key_box.addWidget(self._btn_eye)

        self._btn_verify = QPushButton(self._t("tr_verify_btn").replace("&", "&&"))
        self._btn_verify.setObjectName("Primary")
        self._btn_verify.setFixedHeight(32)
        self._btn_verify.clicked.connect(self._start_verify)
        key_box.addWidget(self._btn_verify)
        form_grid.addLayout(key_box, 1, 1)

        # Step 2: Model selector (locked until API verified; searchable when list is large)
        m_lbl = QLabel(self._t("tr_model_label"))
        m_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        form_grid.addWidget(m_lbl, 2, 0, Qt.AlignmentFlag.AlignCenter)

        m_col = QVBoxLayout()
        m_col.setSpacing(6)
        self._model_filter_edit = QLineEdit()
        self._model_filter_edit.setFixedHeight(32)
        self._model_filter_edit.textChanged.connect(self._on_model_filter_changed)
        self._model_filter_edit.setVisible(False)
        m_col.addWidget(self._model_filter_edit)

        self._model_combo = QComboBox()
        self._model_combo.setEditable(False)
        self._model_combo.setFixedHeight(32)
        self._model_combo.currentIndexChanged.connect(self._on_model_selected)
        m_col.addWidget(self._model_combo)
        form_grid.addLayout(m_col, 2, 1)

        al.addLayout(form_grid)

        # Easy-to-spot Verification Banner
        self._verify_banner = QFrame()
        vb_l = QVBoxLayout(self._verify_banner)
        vb_l.setContentsMargins(12, 10, 12, 10)
        vb_l.setSpacing(3)
        self._verify_title = QLabel()
        self._verify_title.setWordWrap(True)
        vb_l.addWidget(self._verify_title)
        self._verify_detail = QLabel()
        self._verify_detail.setWordWrap(True)
        self._verify_detail.setStyleSheet("font-weight: normal; font-size: 11px;")
        vb_l.addWidget(self._verify_detail)
        al.addWidget(self._verify_banner)
        al.addStretch(1)
        al.addWidget(self._divider())

        # Footer: lock/status centered in left column; action/Save flush at right corner,
        # vertically centered cleanly between divider and dialog bottom (12px top == 12px bottom).
        f_row = QHBoxLayout()
        f_row.setContentsMargins(0, 0, 0, 0)
        f_row.setSpacing(12)

        left_footer = QHBoxLayout()
        left_footer.setContentsMargins(0, 0, 0, 0)
        self._lock_badge = QLabel()
        self._lock_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._lock_badge.setWordWrap(False)
        self._lock_badge.setFixedHeight(32)
        left_footer.addWidget(self._lock_badge, 1)
        f_row.addLayout(left_footer, 1)

        right_footer = QHBoxLayout()
        right_footer.setContentsMargins(0, 0, 0, 0)
        right_footer.setSpacing(8)
        right_footer.addStretch(1)
        if self._gate_mode:
            self._btn_back_review = QPushButton(self._t("tr_back_review_btn"))
            self._btn_back_review.setFixedHeight(32)
            self._btn_back_review.clicked.connect(self.reject)
            right_footer.addWidget(self._btn_back_review)

        self._btn_continue = QPushButton(
            self._t("tr_continue_btn") if self._gate_mode else self._t("save_edit")
        )
        self._btn_continue.setObjectName("Primary")
        self._btn_continue.setFixedHeight(32)
        if not self._gate_mode:
            self._btn_continue.setMinimumWidth(110)
        self._btn_continue.clicked.connect(self._on_continue_clicked)
        right_footer.addWidget(self._btn_continue)
        f_row.addLayout(right_footer, 1)

        al.addLayout(f_row)

        self._pages.addWidget(api_page)

        # Page 1: Glossary
        gl_page = QWidget()
        gl_page.setObjectName("TransparentPane")
        gl = QVBoxLayout(gl_page)
        gl.setContentsMargins(0, 2, 0, 0)
        gl.setSpacing(10)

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

        gl_btns = QHBoxLayout()
        gl_btns.setSpacing(8)
        btn_add = QPushButton(self._t("tr_glossary_add"))
        btn_add.clicked.connect(self._add_glossary_row)
        gl_btns.addWidget(btn_add)
        btn_del = QPushButton(self._t("tr_glossary_del"))
        btn_del.setObjectName("Danger")
        btn_del.clicked.connect(self._delete_glossary_row)
        gl_btns.addWidget(btn_del)
        gl_btns.addStretch(1)
        btn_save_gl = QPushButton(self._t("tr_glossary_save"))
        btn_save_gl.setObjectName("Primary")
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
        self._btn_eye.setText("Hide" if is_pw else "Show")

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
            label = f"★ {m}" if m in rec_set else m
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

    def _set_banner(self, kind: str, title: str, detail: str) -> None:
        p = self._p
        if kind == "ok":
            bg = "#102819" if self._is_dark else "#dcfce7"
            border = p["green_fg"]
            fg = p["green_fg"]
        elif kind == "err":
            bg = "#2c1414" if self._is_dark else "#fee2e2"
            border = "#dc2626"
            fg = "#fecaca" if self._is_dark else "#991b1b"
        else:
            bg = p["inner"]
            border = p["border"]
            fg = p["text"]
        self._verify_banner.setStyleSheet(
            f"QFrame {{ background-color: {bg}; border: 1px solid {border}; border-radius: 0px; }}"
            f"QLabel {{ background: transparent; border: none; color: {fg}; }}"
        )
        self._verify_title.setText(title)
        self._verify_detail.setText(detail)

    def _sync_banner_to_current_state(self) -> None:
        if self.is_current_verified():
            spec = PROVIDER_SPECS[self._provider]
            models = self._current_models_list()
            chosen = self._current_model()
            self._set_banner(
                "ok",
                f"✔  {spec.display_name} ({chosen})",
                f"{self._t('tr_unlock_badge')} · {len(models)} models loaded",
            )
        else:
            self._set_banner(
                "idle",
                f"ℹ  {self._t('tr_verify_idle_title')}",
                self._t("tr_verify_idle_detail"),
            )

    def _update_gate_controls(self) -> None:
        ok = self.is_current_verified()
        self._lock_badge.setText(
            f"✔  {self._t('tr_unlock_badge')}" if ok else f"🔒  {self._t('tr_lock_badge')}"
        )
        self._lock_badge.setStyleSheet(
            f"color: {self._p['green_fg'] if ok else self._p['amber_fg']};"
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
            f"⏳  {self._t('tr_verifying')}",
            PROVIDER_SPECS[self._provider].display_name,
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
                f"✔  {spec.display_name} ({res.model}) · {res.latency_ms} ms",
                res.detail,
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
                f"✖  {spec.display_name} ({res.error_kind.value})",
                res.detail,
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
