"""Tests for Enhance Decoding diagnostics, provider labels, and local FFmpeg discovery."""

from pathlib import Path

from hardsub_extractor.ocr_engine import (
    EnhanceDiagnostics,
    RapidOCREngine,
    format_ocr_provider_label,
)
from hardsub_extractor.pipeline import find_ffmpeg, hwaccel_args


def test_format_ocr_provider_label() -> None:
    assert format_ocr_provider_label("CPUExecutionProvider", "CPUExecutionProvider") == "CPU"
    assert format_ocr_provider_label("DmlExecutionProvider", "DmlExecutionProvider") == "DirectML"
    assert format_ocr_provider_label("DmlExecutionProvider", "CPUExecutionProvider") == "DML-det+CPU"
    assert format_ocr_provider_label("CPUExecutionProvider", "DmlExecutionProvider") == "CPU+DML-rec"
    assert format_ocr_provider_label("CUDAExecutionProvider", "CUDAExecutionProvider") == "CUDA"
    assert format_ocr_provider_label("OpenVINOExecutionProvider", "CPUExecutionProvider") == "OV-det+CPU"


def test_enhance_diagnostics_accel_label() -> None:
    d_none = EnhanceDiagnostics(
        ok=False,
        decode_gpu=False,
        decode_label="CPU",
        ocr_gpu=False,
        ocr_label="CPU",
        det_provider="CPUExecutionProvider",
        rec_provider="CPUExecutionProvider",
        detail="none",
    )
    assert d_none.accel_label == "CPU"

    d_dec_only = EnhanceDiagnostics(
        ok=True,
        decode_gpu=True,
        decode_label="D3D11VA",
        ocr_gpu=False,
        ocr_label="CPU",
        det_provider="CPUExecutionProvider",
        rec_provider="CPUExecutionProvider",
        detail="ok",
    )
    assert d_dec_only.accel_label == "D3D11VA + CPU"

    d_both = EnhanceDiagnostics(
        ok=True,
        decode_gpu=True,
        decode_label="D3D11VA",
        ocr_gpu=True,
        ocr_label="DirectML",
        det_provider="DmlExecutionProvider",
        rec_provider="DmlExecutionProvider",
        detail="ok",
    )
    assert d_both.accel_label == "D3D11VA + DirectML"


def test_find_ffmpeg_finds_local_bin(tmp_path: Path, monkeypatch) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake_ff = bin_dir / "ffmpeg.exe"
    fake_ff.write_bytes(b"")
    monkeypatch.chdir(tmp_path)
    found = find_ffmpeg()
    assert found is not None
    assert Path(found).name in ("ffmpeg.exe", "ffmpeg")


def test_hwaccel_args_valid() -> None:
    flags, label = hwaccel_args()
    assert "-hwaccel" in flags
    assert bool(label)


def test_rapidocr_engine_cpu_mode_defaults() -> None:
    eng = RapidOCREngine(enhance_decoding=False)
    assert eng.active_provider_label == "CPU"
    assert eng.det_provider == "CPUExecutionProvider"
    assert eng.rec_provider == "CPUExecutionProvider"
