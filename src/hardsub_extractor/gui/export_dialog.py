"""Full MP4 Export dialog & background FFmpeg render worker for Stage 4."""

from __future__ import annotations

import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

from PySide6.QtCore import QThread, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from ..video_editor import (
    ExportProgress,
    ExportResult,
    ExportSettings,
    VideoEditorProject,
    detect_available_h264_encoders,
    run_ffmpeg_export,
)


class ExportVideoWorker(QThread):
    """Runs FFmpeg export on a background thread and emits live progress & stats."""

    progress = Signal(object)
    finished_ok = Signal(object)
    cancelled = Signal()
    failed = Signal(str)

    def __init__(
        self,
        project: VideoEditorProject,
        settings: ExportSettings,
        stop_event: threading.Event,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._project = project
        self._settings = settings
        self._stop_event = stop_event

    def run(self) -> None:
        try:
            res = run_ffmpeg_export(
                self._project,
                self._settings,
                progress_cb=lambda p: self.progress.emit(p),
                stop_event=self._stop_event,
            )
            self.finished_ok.emit(res)
        except Exception as exc:
            if self._stop_event.is_set() or "cancelled" in str(exc).lower():
                self.cancelled.emit()
            else:
                self.failed.emit(str(exc))


class ExportVideoDialog(QDialog):
    """Full MP4 Export modal exposing encoder, CRF/bitrate, FPS, resolution, live stats, and result."""

    def __init__(
        self,
        *,
        project: VideoEditorProject,
        t_fn: Callable[..., str],
        theme_tokens: dict[str, str],
        on_toast: Callable[[bool, str], None] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._project = project
        self._t = t_fn
        self._p = theme_tokens
        self._on_toast = on_toast
        self._worker: ExportVideoWorker | None = None
        self._stop_event = threading.Event()
        self._encoders = detect_available_h264_encoders()
        self._last_output_path: str = ""

        self.setModal(True)
        self.setFixedWidth(600)
        self.setWindowTitle(self._t("ed_export_title"))
        self._build_ui()

    def _build_ui(self) -> None:
        p = self._p
        self.setStyleSheet(
            f"QDialog {{ background-color: {p['card']}; color: {p['text']}; "
            f"border: 1px solid {p['border']}; }}"
        )
        root = QVBoxLayout(self)
        root.setContentsMargins(20, 16, 20, 16)
        root.setSpacing(10)

        title = QLabel(self._t("ed_export_title"))
        title.setObjectName("CardTitle")
        root.addWidget(title)

        sub = QLabel(self._t("ed_export_subtitle"))
        sub.setObjectName("Muted")
        sub.setWordWrap(True)
        root.addWidget(sub)

        grid = QGridLayout()
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(8)
        grid.setColumnStretch(1, 1)

        # Output path
        grid.addWidget(QLabel(self._t("ed_export_path")), 0, 0)
        path_row = QHBoxLayout()
        path_row.setSpacing(6)
        default_out = ""
        if self._project.video_path:
            vp = Path(self._project.video_path)
            default_out = str(vp.with_name(f"{vp.stem}_edited_vi.mp4"))
        self._path_edit = QLineEdit(default_out)
        path_row.addWidget(self._path_edit, 1)
        btn_browse = QPushButton("...")
        btn_browse.setFixedWidth(38)
        btn_browse.clicked.connect(self._browse_output)
        path_row.addWidget(btn_browse)
        grid.addLayout(path_row, 0, 1)

        # Encoder
        grid.addWidget(QLabel(self._t("ed_export_encoder")), 1, 0)
        self._enc_combo = QComboBox()
        best = self._encoders[0] if self._encoders else "libx264"
        self._enc_combo.addItem(f"Auto ({best})", "auto")
        for enc in self._encoders:
            self._enc_combo.addItem(enc, enc)
        grid.addWidget(self._enc_combo, 1, 1)

        # Rate mode + CRF / Bitrate
        grid.addWidget(QLabel(self._t("ed_export_rate_mode")), 2, 0)
        rate_row = QHBoxLayout()
        rate_row.setSpacing(8)
        self._rate_combo = QComboBox()
        self._rate_combo.addItem("CRF (Quality)", "crf")
        self._rate_combo.addItem("Bitrate (kbps)", "bitrate")
        self._rate_combo.currentIndexChanged.connect(self._sync_rate_inputs)
        rate_row.addWidget(self._rate_combo, 1)

        self._crf_spin = QSpinBox()
        self._crf_spin.setRange(14, 32)
        self._crf_spin.setValue(20)
        self._crf_spin.setPrefix("CRF ")
        rate_row.addWidget(self._crf_spin)

        self._br_spin = QSpinBox()
        self._br_spin.setRange(800, 25000)
        self._br_spin.setSingleStep(500)
        self._br_spin.setValue(4500)
        self._br_spin.setSuffix(" kbps")
        self._br_spin.setVisible(False)
        rate_row.addWidget(self._br_spin)
        grid.addLayout(rate_row, 2, 1)

        # Resolution & FPS
        grid.addWidget(QLabel(self._t("ed_export_res_fps")), 3, 0)
        rf_row = QHBoxLayout()
        rf_row.setSpacing(8)
        self._res_combo = QComboBox()
        self._res_combo.addItem("Original", "original")
        self._res_combo.addItem("1080p", "1080p")
        self._res_combo.addItem("720p", "720p")
        rf_row.addWidget(self._res_combo, 1)

        self._fps_combo = QComboBox()
        self._fps_combo.addItem("Source FPS", 0.0)
        self._fps_combo.addItem("24 fps", 24.0)
        self._fps_combo.addItem("30 fps", 30.0)
        self._fps_combo.addItem("60 fps", 60.0)
        rf_row.addWidget(self._fps_combo, 1)

        self._preset_combo = QComboBox()
        for pr in ("veryfast", "fast", "medium", "slow"):
            self._preset_combo.addItem(pr, pr)
        self._preset_combo.setCurrentText("medium")
        rf_row.addWidget(self._preset_combo, 1)
        grid.addLayout(rf_row, 3, 1)

        root.addLayout(grid)

        # Progress bar & live stats
        self._progress_bar = QProgressBar()
        self._progress_bar.setRange(0, 100)
        self._progress_bar.setValue(0)
        root.addWidget(self._progress_bar)

        self._status_lbl = QLabel(self._t("ed_export_ready"))
        self._status_lbl.setWordWrap(True)
        root.addWidget(self._status_lbl)

        self._result_box = QTextEdit()
        self._result_box.setReadOnly(True)
        self._result_box.setFixedHeight(112)
        self._result_box.setStyleSheet(
            "font-family: Consolas, monospace; font-size: 11px; font-weight: normal;"
        )
        self._result_box.setPlainText(
            f"Source: {self._project.video_path or '—'}\n"
            f"Masks: {sum(1 for m in self._project.masks if m.has_blur and m.enabled)} active · "
            f"Subtitles: {len(self._project.subtitles)} lines"
        )
        root.addWidget(self._result_box)

        # Buttons
        btn_row = QHBoxLayout()
        self._btn_open_folder = QPushButton("Open Folder")
        self._btn_open_folder.setEnabled(False)
        self._btn_open_folder.clicked.connect(self._open_output_folder)
        btn_row.addWidget(self._btn_open_folder)

        btn_row.addStretch(1)
        self._btn_cancel = QPushButton(self._t("ed_export_cancel"))
        self._btn_cancel.clicked.connect(self._on_cancel)
        btn_row.addWidget(self._btn_cancel)

        self._btn_start = QPushButton(self._t("ed_export_start"))
        self._btn_start.setObjectName("Primary")
        self._btn_start.clicked.connect(self._start_export)
        btn_row.addWidget(self._btn_start)
        root.addLayout(btn_row)

    def _browse_output(self) -> None:
        cur = self._path_edit.text().strip() or "output_edited.mp4"
        path, _ = QFileDialog.getSaveFileName(
            self,
            self._t("ed_export_title"),
            cur,
            "MP4 Video (*.mp4)",
        )
        if path:
            self._path_edit.setText(path)

    def _sync_rate_inputs(self) -> None:
        is_crf = self._rate_combo.currentData() == "crf"
        self._crf_spin.setVisible(is_crf)
        self._br_spin.setVisible(not is_crf)

    def build_settings(self) -> ExportSettings:
        return ExportSettings(
            output_path=self._path_edit.text().strip(),
            encoder=str(self._enc_combo.currentData() or "auto"),
            rate_mode=str(self._rate_combo.currentData() or "crf"),
            crf=int(self._crf_spin.value()),
            bitrate_kbps=int(self._br_spin.value()),
            preset=str(self._preset_combo.currentData() or "medium"),
            fps=float(self._fps_combo.currentData() or 0.0),
            resolution=str(self._res_combo.currentData() or "original"),
        )

    def _start_export(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        settings = self.build_settings()
        if not settings.output_path:
            self._status_lbl.setText("Please choose an output .mp4 path.")
            return
        if not self._project.video_path or not Path(self._project.video_path).exists():
            self._status_lbl.setText("No source video loaded in the editor.")
            return

        self._stop_event.clear()
        self._last_output_path = ""
        self._btn_open_folder.setEnabled(False)
        self._btn_start.setEnabled(False)
        self._btn_cancel.setEnabled(True)
        self._progress_bar.setValue(0)
        self._status_lbl.setText(self._t("ed_export_running"))
        self._result_box.setPlainText(
            f"Starting render -> {settings.output_path}\n"
            f"Requested encoder: {settings.encoder} · Resolution: {settings.resolution}"
        )

        self._worker = ExportVideoWorker(self._project, settings, self._stop_event, self)
        self._worker.progress.connect(self._on_progress)
        self._worker.finished_ok.connect(self._on_done)
        self._worker.cancelled.connect(self._on_cancelled)
        self._worker.failed.connect(self._on_failed)
        self._worker.start()

    def _on_progress(self, prog: ExportProgress) -> None:
        self._progress_bar.setValue(int(round(prog.percent)))
        out_s = prog.out_time_ms / 1000.0
        tot_s = max(0.1, prog.total_ms / 1000.0)
        size_mb = prog.total_size_bytes / (1024.0 * 1024.0)
        eta_txt = f"{prog.eta_sec:.0f}s" if prog.eta_sec > 0 else "—"
        self._status_lbl.setText(
            f"{prog.percent:.1f}%  |  Frame {prog.frame}/{prog.total_frames}  |  "
            f"Speed {prog.speed or '…'}  |  ETA {eta_txt}"
        )
        self._result_box.setPlainText(
            f"Encoder: {prog.encoder or '—'}   |   Time: {out_s:.1f}s / {tot_s:.1f}s\n"
            f"Frames: {prog.frame} / {prog.total_frames}   |   Bitrate: {prog.bitrate or '—'}\n"
            f"Written: {size_mb:.2f} MB   |   Speed: {prog.speed or '—'}   |   ETA: {eta_txt}"
        )

    def _on_done(self, res: ExportResult) -> None:
        self._btn_start.setEnabled(True)
        self._btn_cancel.setEnabled(True)
        self._progress_bar.setValue(100)
        self._last_output_path = res.output_path
        self._btn_open_folder.setEnabled(Path(res.output_path).exists())
        size_mb = res.file_size_bytes / (1024.0 * 1024.0)
        dur_s = res.duration_ms / 1000.0
        self._status_lbl.setText(
            f"✔ Export complete ({size_mb:.2f} MB in {res.elapsed_sec:.1f}s)"
        )
        self._result_box.setPlainText(
            f"Output:     {res.output_path}\n"
            f"Encoder:    {res.encoder}   |   Resolution: {res.resolution}\n"
            f"Duration:   {dur_s:.1f}s ({res.frames_encoded} frames)\n"
            f"File Size:  {size_mb:.2f} MB ({res.file_size_bytes:,} bytes)\n"
            f"Elapsed:    {res.elapsed_sec:.2f}s   |   Avg Speed: {res.avg_speed}"
        )
        if self._on_toast is not None:
            self._on_toast(True, self._t("ed_export_ok_toast", path=Path(res.output_path).name))

    def _on_cancelled(self) -> None:
        self._btn_start.setEnabled(True)
        self._btn_cancel.setEnabled(True)
        self._progress_bar.setValue(0)
        self._status_lbl.setText("Export cancelled. Partial file cleaned up.")
        self._result_box.setPlainText("Export cancelled cleanly by user.")

    def _on_failed(self, err: str) -> None:
        self._btn_start.setEnabled(True)
        self._btn_cancel.setEnabled(True)
        self._status_lbl.setText("Export failed.")
        self._result_box.setPlainText(f"FFmpeg Error:\n{err}")
        if self._on_toast is not None:
            self._on_toast(False, err)

    def _open_output_folder(self) -> None:
        if self._last_output_path:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(self._last_output_path).parent)))

    def _on_cancel(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._stop_event.set()
            self._btn_cancel.setEnabled(False)
            self._status_lbl.setText("Cancelling export...")
            return
        self.reject()

    def closeEvent(self, event: Any) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._stop_event.set()
            self._worker.wait(5000)
        super().closeEvent(event)
