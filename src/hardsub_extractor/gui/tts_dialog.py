from __future__ import annotations

import threading
from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QCompleter,
    QDialog,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from hardsub_extractor.models import SubtitleSegment
from hardsub_extractor.tts_sync import (
    TTSOptions,
    TTSProgress,
    TTSResult,
    list_tts_languages,
    list_tts_voices,
    run_timeline_synced_tts,
)


class TTSWorker(QThread):
    """Background worker running timeline-synced TTS synthesis."""

    progress_changed = Signal(object)
    finished_result = Signal(object)
    failed = Signal(str)
    cancelled = Signal()

    def __init__(
        self,
        segments: list[SubtitleSegment],
        options: TTSOptions,
        *,
        timeline_offset_ms: int = 0,
        source_in_ms: int = 0,
        clip_duration_ms: int | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._segments = list(segments)
        self._options = options
        self._timeline_offset_ms = timeline_offset_ms
        self._source_in_ms = source_in_ms
        self._clip_duration_ms = clip_duration_ms
        self._stop_event = threading.Event()

    def cancel(self) -> None:
        self._stop_event.set()

    def run(self) -> None:
        try:
            result = run_timeline_synced_tts(
                self._segments,
                self._options,
                timeline_offset_ms=self._timeline_offset_ms,
                source_in_ms=self._source_in_ms,
                clip_duration_ms=self._clip_duration_ms,
                progress_cb=lambda prog: self.progress_changed.emit(prog),
                stop_event=self._stop_event,
            )
            if self._stop_event.is_set():
                self.cancelled.emit()
                return
            self.finished_result.emit(result)
        except InterruptedError:
            self.cancelled.emit()
        except Exception as exc:
            if self._stop_event.is_set():
                self.cancelled.emit()
            else:
                self.failed.emit(str(exc))


_DEFAULT_TOKENS = {
    "bg": "#121214",
    "card": "#18181B",
    "inner": "#101012",
    "elev": "#222226",
    "elev_hover": "#2C2C31",
    "border": "#28282D",
    "border_soft": "#202024",
    "text": "#EDEDEF",
    "text_2": "#A1A1AA",
    "muted": "#85858E",
    "accent": "#E09F3E",
    "primary_bg": "#EDEDEF",
    "primary_hover": "#FFFFFF",
    "primary_fg": "#121214",
    "disabled_bg": "#1E1E22",
    "disabled_fg": "#64646C",
    "slider_track": "#2B2B31",
}


class TTSOptionsDialog(QDialog):
    """Dialog configuring CapCut TTS voice, timing options, and running sync."""

    def __init__(
        self,
        segments: list[SubtitleSegment],
        default_output_path: str,
        *,
        timeline_offset_ms: int = 0,
        source_in_ms: int = 0,
        clip_duration_ms: int | None = None,
        theme_tokens: dict[str, str] | None = None,
        t_fn: Callable[[str], str] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._segments = list(segments)
        self._timeline_offset_ms = timeline_offset_ms
        self._source_in_ms = source_in_ms
        self._clip_duration_ms = clip_duration_ms
        self._p = dict(_DEFAULT_TOKENS)
        if theme_tokens:
            self._p.update(theme_tokens)
        self._t_fn = t_fn
        self._worker: TTSWorker | None = None
        self._result: TTSResult | None = None
        self._closing_cancel = False

        self.setModal(True)
        self.setMinimumWidth(560)
        self.setWindowTitle(self._tr("ed_tts_title", "Text to Speech (SRT Sync)"))
        self._apply_theme()
        self._build_ui(default_output_path)
        self._populate_languages()

    def _tr(self, key: str, fallback: str) -> str:
        if self._t_fn is not None:
            val = self._t_fn(key)
            if val and val != key:
                return val
        return fallback

    @property
    def result_audio(self) -> TTSResult | None:
        return self._result

    def _apply_theme(self) -> None:
        p = self._p
        self.setStyleSheet(
            f"""
            QDialog {{
                background-color: {p['card']};
                color: {p['text']};
                border: 1px solid {p['border']};
            }}
            QLabel {{
                color: {p['text']};
                font-size: 12px;
                font-weight: 400;
                background: transparent;
            }}
            QLabel#subtitleLabel {{
                color: {p['text_2']};
                font-size: 12px;
            }}
            QLabel#monoStatus {{
                color: {p['text_2']};
                font-family: "Consolas", "Cascadia Mono", monospace;
                font-size: 12px;
                font-weight: 500;
            }}
            QLineEdit, QPlainTextEdit {{
                background-color: {p['inner']};
                color: {p['text']};
                border: 1px solid {p['border']};
                border-radius: 8px;
                padding: 6px 10px;
                font-size: 12px;
            }}
            QComboBox {{
                background-color: {p['elev']};
                color: {p['text']};
                border: 1px solid {p['border']};
                border-radius: 8px;
                padding: 5px 10px;
                font-size: 12px;
            }}
            QPlainTextEdit {{
                font-family: "Consolas", "Cascadia Mono", monospace;
                font-size: 11px;
            }}
            QComboBox:focus, QLineEdit:focus {{
                border-color: {p['accent']};
            }}
            QCheckBox {{
                color: {p['text']};
                spacing: 8px;
                font-size: 12px;
                background: transparent;
            }}
            QProgressBar {{
                background-color: {p['slider_track']};
                border: none;
                border-radius: 4px;
                text-align: center;
                color: {p['text']};
                height: 16px;
                font-family: "Consolas", monospace;
                font-size: 11px;
            }}
            QProgressBar::chunk {{
                background-color: {p['accent']};
                border-radius: 4px;
            }}
            QPushButton {{
                background-color: {p['elev']};
                color: {p['text']};
                border: 1px solid {p['border']};
                border-radius: 8px;
                padding: 6px 14px;
                font-size: 12px;
                font-weight: 500;
            }}
            QPushButton:hover {{
                background-color: {p['elev_hover']};
            }}
            QPushButton#primaryBtn {{
                background-color: {p['primary_bg']};
                border: none;
                color: {p['primary_fg']};
                font-weight: 600;
            }}
            QPushButton#primaryBtn:hover {{
                background-color: {p['primary_hover']};
            }}
            QPushButton#primaryBtn:disabled {{
                background-color: {p['disabled_bg']};
                color: {p['disabled_fg']};
            }}
            """
        )

    def _build_ui(self, default_output_path: str) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(20, 16, 20, 16)
        root.setSpacing(12)

        subtitle = QLabel(
            self._tr(
                "ed_tts_subtitle",
                "Synthesize timeline-synced speech from T1 subtitles onto track A2",
            )
        )
        subtitle.setObjectName("subtitleLabel")
        subtitle.setWordWrap(True)
        root.addWidget(subtitle)

        form = QFormLayout()
        form.setSpacing(12)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        self._lang_combo = QComboBox()
        self._lang_combo.currentIndexChanged.connect(self._on_language_changed)
        form.addRow(self._tr("ed_tts_lang", "Language:"), self._lang_combo)

        self._voice_combo = QComboBox()
        self._voice_combo.setEditable(True)
        self._voice_combo.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self._voice_combo.setMaxVisibleItems(14)
        completer = self._voice_combo.completer()
        if completer is not None:
            completer.setFilterMode(Qt.MatchFlag.MatchContains)
            completer.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
            completer.setCompletionMode(QCompleter.CompletionMode.PopupCompletion)
        form.addRow(self._tr("ed_tts_voice", "Voice:"), self._voice_combo)

        self._speed_combo = QComboBox()
        self._speed_combo.addItem(self._tr("ed_tts_speed_unlimited", "Unlimited"), None)
        self._speed_combo.addItem("1.5x", 1.5)
        self._speed_combo.addItem("1.8x", 1.8)
        self._speed_combo.addItem("2.0x", 2.0)
        form.addRow(self._tr("ed_tts_max_speed", "Max Speed-Up:"), self._speed_combo)

        self._gap_spill_check = QCheckBox(
            self._tr("ed_tts_gap_spill", "Allow spill into silent gap before next subtitle")
        )
        form.addRow("", self._gap_spill_check)

        out_row = QHBoxLayout()
        out_row.setSpacing(8)
        self._output_edit = QLineEdit(default_output_path)
        self._browse_btn = QPushButton(self._tr("ed_tts_browse", "Browse"))
        self._browse_btn.clicked.connect(self._on_browse_output)
        out_row.addWidget(self._output_edit, 1)
        out_row.addWidget(self._browse_btn)
        form.addRow(self._tr("ed_tts_output", "Output MP3:"), out_row)

        root.addLayout(form)

        cue_count = sum(1 for seg in self._segments if (seg.translated_text or seg.text or "").strip())
        self._status_label = QLabel(f"0 / {cue_count} cues")
        self._status_label.setObjectName("monoStatus")
        root.addWidget(self._status_label)

        self._progress_bar = QProgressBar()
        self._progress_bar.setRange(0, 100)
        self._progress_bar.setValue(0)
        root.addWidget(self._progress_bar)

        self._log_box = QPlainTextEdit()
        self._log_box.setReadOnly(True)
        self._log_box.setMaximumHeight(110)
        root.addWidget(self._log_box)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        self._cancel_btn = QPushButton(self._tr("ed_tts_cancel", "Cancel"))
        self._cancel_btn.clicked.connect(self._on_cancel_clicked)
        self._start_btn = QPushButton(self._tr("ed_tts_start", "Generate + Add to A2"))
        self._start_btn.setObjectName("primaryBtn")
        self._start_btn.clicked.connect(self._on_start_clicked)
        if cue_count == 0:
            self._start_btn.setEnabled(False)
        btn_row.addWidget(self._cancel_btn)
        btn_row.addWidget(self._start_btn)
        root.addLayout(btn_row)

    def _populate_languages(self) -> None:
        langs = list_tts_languages()
        self._lang_combo.blockSignals(True)
        self._lang_combo.clear()
        if "vi-VN" in langs:
            self._lang_combo.addItem("vi-VN", "vi-VN")
        for lang in langs:
            if lang != "vi-VN":
                self._lang_combo.addItem(lang, lang)
        self._lang_combo.addItem(self._tr("ed_tts_lang_all", "All Languages"), "All")
        self._lang_combo.setCurrentIndex(0)
        self._lang_combo.blockSignals(False)
        self._populate_voices(self._lang_combo.currentData())

    def _populate_voices(self, lang_filter: str | None) -> None:
        lang_arg = None if not lang_filter or lang_filter == "All" else str(lang_filter)
        voices = sorted(
            list_tts_voices(lang_arg),
            key=lambda v: (0 if v.voice_type == "BV074_streaming" else 1, v.display_name.lower()),
        )
        self._voice_combo.clear()
        default_idx = 0
        for idx, voice in enumerate(voices):
            label = f"{voice.display_name} ({voice.voice_type}) [{voice.lang}]"
            self._voice_combo.addItem(label, voice.voice_type)
            if voice.voice_type == "BV074_streaming":
                default_idx = idx
        if voices:
            self._voice_combo.setCurrentIndex(default_idx)

    def _on_language_changed(self) -> None:
        self._populate_voices(self._lang_combo.currentData())

    def _on_browse_output(self) -> None:
        current = self._output_edit.text().strip() or "tts_synced.mp3"
        path, _ = QFileDialog.getSaveFileName(
            self,
            self._tr("ed_tts_output", "Output MP3"),
            current,
            "MP3 Audio (*.mp3)",
        )
        if path:
            if not path.lower().endswith(".mp3"):
                path += ".mp3"
            self._output_edit.setText(path)

    def _selected_voice_type(self) -> str:
        idx = self._voice_combo.currentIndex()
        if idx >= 0 and self._voice_combo.itemText(idx) == self._voice_combo.currentText():
            data = self._voice_combo.itemData(idx)
            if data:
                return str(data)
        text = self._voice_combo.currentText().strip()
        for i in range(self._voice_combo.count()):
            data = self._voice_combo.itemData(i)
            if text == str(data) or text in self._voice_combo.itemText(i):
                return str(data)
        return "BV074_streaming"

    def _build_options(self) -> TTSOptions:
        lang = str(self._lang_combo.currentData() or "vi-VN")
        out = self._output_edit.text().strip()
        if not out:
            out = str(Path.cwd() / ".hardsub_cache" / "tts_synced.mp3")
        return TTSOptions(
            language=lang,
            voice=self._selected_voice_type(),
            max_speed=self._speed_combo.currentData(),
            allow_gap_spill=self._gap_spill_check.isChecked(),
            output_path=out,
            batch_size=30,
        )

    def _set_running(self, running: bool) -> None:
        self._lang_combo.setEnabled(not running)
        self._voice_combo.setEnabled(not running)
        self._speed_combo.setEnabled(not running)
        self._gap_spill_check.setEnabled(not running)
        self._output_edit.setEnabled(not running)
        self._browse_btn.setEnabled(not running)
        self._start_btn.setEnabled(not running)

    def _on_start_clicked(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        options = self._build_options()
        self._log_box.clear()
        self._progress_bar.setValue(0)
        self._append_log(f"Voice: {options.voice} -> {options.output_path}")
        self._set_running(True)

        worker = TTSWorker(
            self._segments,
            options,
            timeline_offset_ms=self._timeline_offset_ms,
            source_in_ms=self._source_in_ms,
            clip_duration_ms=self._clip_duration_ms,
            parent=self,
        )
        worker.progress_changed.connect(self._on_progress)
        worker.finished_result.connect(self._on_finished)
        worker.failed.connect(self._on_failed)
        worker.cancelled.connect(self._on_cancelled)
        self._worker = worker
        worker.start()

    def _append_log(self, msg: str) -> None:
        if msg:
            self._log_box.appendPlainText(msg)

    def _on_progress(self, prog: TTSProgress) -> None:
        self._progress_bar.setValue(int(max(0.0, min(100.0, prog.percent))))
        if prog.total_cues > 0:
            self._status_label.setText(
                f"{prog.cues_done}/{prog.total_cues} "
                f"(batch {prog.current_batch}/{max(1, prog.total_batches)})"
            )
        self._append_log(prog.message)

    def _on_finished(self, res: TTSResult) -> None:
        self._result = res
        self._progress_bar.setValue(100)
        self._set_running(False)
        self.accept()

    def _on_failed(self, err: str) -> None:
        self._set_running(False)
        self._append_log(f"ERROR: {err}")
        self._status_label.setText(err)

    def _on_cancelled(self) -> None:
        self._set_running(False)
        self._append_log("Cancelled.")
        if self._closing_cancel:
            self.reject()

    def _on_cancel_clicked(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._closing_cancel = True
            self._cancel_btn.setEnabled(False)
            self._worker.cancel()
        else:
            self.reject()

    def closeEvent(self, event) -> None:  # type: ignore[override]
        if self._worker is not None and self._worker.isRunning():
            self._closing_cancel = True
            self._worker.cancel()
            self._worker.wait(5000)
        super().closeEvent(event)
