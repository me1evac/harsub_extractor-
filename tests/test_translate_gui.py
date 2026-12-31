"""Tests for the dedicated Screen 3 Translate UI, API key gate, and Approved-only view."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QDialog

from hardsub_extractor.gui.app import _THEMES, HardSubApp
from hardsub_extractor.gui.translate_dialog import TranslateSettingsDialog
from hardsub_extractor.models import (
    ApiErrorKind,
    ReviewStatus,
    SubtitleSegment,
    TranslationProvider,
)
from hardsub_extractor.translator import ApiVerificationResult, api_key_signature


def _get_app() -> QApplication:
    return QApplication.instance() or QApplication([])


def test_translate_tab_requires_verified_api_and_shows_approved_only(monkeypatch) -> None:
    app = _get_app()
    win = HardSubApp()
    win.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    try:
        # Ensure clean unverified state regardless of any cached .hardsub_cache/settings.json.
        win._tr_keys.clear()
        win._tr_verified_sigs.clear()
        win._update_translate_api_ui()

        win._segments = [
            SubtitleSegment(1, 0, 800, "什么？", 0.92, ReviewStatus.APPROVED, translated_text="Cái gì?"),
            SubtitleSegment(2, 900, 1500, "小人？", 0.65, ReviewStatus.NEEDS_REVIEW, ["Low confidence"]),
            SubtitleSegment(3, 1600, 2600, "走吧", 0.95, ReviewStatus.APPROVED, translated_text=""),
        ]

        # Switching to Translate without a verified API key triggers gate modal and refuses entry on reject.
        gate_calls: list[bool] = []

        def _fake_gate(*, gate_mode: bool = False) -> int:
            gate_calls.append(gate_mode)
            return int(QDialog.DialogCode.Rejected)

        monkeypatch.setattr(win, "_open_translate_settings", _fake_gate)
        win._switch_tab("translate")
        app.processEvents()
        assert gate_calls == [True]
        assert win._active_tab != "translate"
        assert not win._btn_tr_run.isEnabled()

        # Now provide a verified API signature + fetched models and enter Translate tab cleanly.
        win._tr_provider = TranslationProvider.GEMINI
        win._tr_models["gemini"] = "gemini-2.5-flash"
        win._tr_available_models["gemini"] = ["gemini-2.5-flash", "gemini-2.5-pro"]
        win._tr_keys["gemini"] = "verified-demo-key"
        win._tr_verified_sigs["gemini"] = api_key_signature(
            TranslationProvider.GEMINI, "verified-demo-key"
        )
        win._switch_tab("translate")
        app.processEvents()

        assert win._active_tab == "translate"
        assert win._btn_tr_run.isEnabled()
        # Table must show ONLY the 2 Approved rows in 2 columns (Original | Vietnamese).
        assert win._tr_table.columnCount() == 2
        assert win._tr_table.rowCount() == 2
        assert win._tr_row_to_seg_idx == [0, 2]
        assert win._tr_table.item(0, 0).text() == "什么？"
        assert win._tr_table.item(0, 1).text() == "Cái gì?"
        assert win._tr_table.item(1, 0).text() == "走吧"
        assert win._tr_table.item(1, 1).text() == "—"

        # Selecting row 1 loads Inspector & Save updates translated_text without touching confidence.
        win._tr_table.selectRow(1)
        app.processEvents()
        assert win._tr_selected_seg_idx == 2
        win._tr_edit_vi.setPlainText("Đi thôi")
        win._tr_save_current()
        assert win._segments[2].translated_text == "Đi thôi"
        assert win._tr_table.item(1, 1).text() == "Đi thôi"
    finally:
        win.close()


def test_translate_dialog_locks_models_until_verified_and_supports_search() -> None:
    app = _get_app()
    win = HardSubApp()
    win.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    dlg = TranslateSettingsDialog(
        t_fn=win._t,
        theme_tokens=_THEMES["dark"],
        is_dark=True,
        active_provider=TranslationProvider.OPENROUTER,
        models_by_provider={},
        keys_by_provider={},
        verified_sigs={},
        available_models_by_provider={},
        gate_mode=True,
        parent=win,
    )
    dlg.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    dlg.show()
    app.processEvents()
    try:
        # API settings modal uses sharp 0px corners and flat transparent Save buttons (white text, no white fill).
        dlg_css = dlg.styleSheet()
        assert "border-radius: 0px" in dlg_css
        assert "border-radius: 12px" not in dlg_css
        assert "background-color: transparent; color: #ffffff;" in dlg_css

        # Before verification: Model dropdown is locked and Continue is disabled.
        assert not dlg._model_combo.isEnabled()
        assert not dlg._btn_continue.isEnabled()
        assert not dlg._model_filter_edit.isVisible()

        # Simulate successful verification returning 12 models (>10 enables live search box).
        fetched = ["google/gemini-2.5-flash"] + [f"vendor/model-{i:02d}" for i in range(11)]
        dlg._key_edit.setText("or-test-key")
        dlg._on_verify_done(
            ApiVerificationResult(
                ok=True,
                provider=TranslationProvider.OPENROUTER,
                model="google/gemini-2.5-flash",
                latency_ms=140,
                status_code=200,
                error_kind=ApiErrorKind.OK,
                detail="Verified OpenRouter in 140 ms · 12 models available.",
                available_models=fetched,
            )
        )
        app.processEvents()

        assert dlg._model_combo.isEnabled()
        assert dlg._btn_continue.isEnabled()
        assert dlg._model_filter_edit.isVisible()
        assert dlg._model_combo.count() == 12
        assert dlg._model_combo.itemData(0) == "google/gemini-2.5-flash"

        # Searching filters the dropdown and selecting a model keeps verification valid.
        dlg._model_filter_edit.setText("model-05")
        assert dlg._model_combo.count() == 1
        assert dlg._model_combo.itemData(0) == "vendor/model-05"
        dlg._model_combo.setCurrentIndex(0)
        assert dlg.is_current_verified()

        # Editing the API key immediately invalidates & re-locks the model dropdown.
        dlg._key_edit.setText("changed-key")
        assert not dlg.is_current_verified()
        assert not dlg._model_combo.isEnabled()
        assert not dlg._btn_continue.isEnabled()
    finally:
        dlg.close()
        win.close()
