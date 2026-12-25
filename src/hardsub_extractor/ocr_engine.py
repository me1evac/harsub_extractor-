"""RapidOCR wrapper tuned for Simplified & Traditional Chinese subtitles on CPU."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .models import ScriptMode


@dataclass
class OCRResult:
    """Combined multi-line OCR output for a single frame."""

    text: str
    confidence: float


def _box_center_y(box: Any) -> float:
    return sum(float(pt[1]) for pt in box) / max(1, len(box))


def _box_left_x(box: Any) -> float:
    return min(float(pt[0]) for pt in box)


def assemble_lines(raw_items: list[Any]) -> OCRResult:
    """Sort RapidOCR boxes top-to-bottom, left-to-right and join into subtitle text.

    Handles both single-line and two-line hard subtitles cleanly.
    """
    if not raw_items:
        return OCRResult(text="", confidence=0.0)

    parsed: list[tuple[float, float, float, str, float]] = []
    for item in raw_items:
        if not item or len(item) < 3:
            continue
        box, text, score = item[0], str(item[1]).strip(), float(item[2])
        if not text:
            continue
        ys = [float(pt[1]) for pt in box]
        height = max(1.0, max(ys) - min(ys))
        parsed.append((_box_center_y(box), _box_left_x(box), height, text, score))

    if not parsed:
        return OCRResult(text="", confidence=0.0)

    # Sort primarily by vertical center
    parsed.sort(key=lambda t: t[0])

    # Group boxes sitting on the same visual line
    lines: list[list[tuple[float, float, float, str, float]]] = []
    for entry in parsed:
        cy, _, height, _, _ = entry
        if not lines:
            lines.append([entry])
            continue
        prev_cy = lines[-1][0][0]
        prev_h = lines[-1][0][2]
        if abs(cy - prev_cy) <= max(height, prev_h) * 0.55:
            lines[-1].append(entry)
        else:
            lines.append([entry])

    joined_lines: list[str] = []
    scores: list[float] = []
    for line in lines:
        line.sort(key=lambda t: t[1])
        line_text = " ".join(t[3] for t in line).strip()
        if line_text:
            joined_lines.append(line_text)
            scores.extend(t[4] for t in line)

    if not joined_lines:
        return OCRResult(text="", confidence=0.0)

    return OCRResult(
        text="\n".join(joined_lines),
        confidence=sum(scores) / len(scores),
    )


def detect_best_gpu_provider() -> str | None:
    """Return the best available GPU ONNX Runtime execution provider, or None for CPU."""
    try:
        import onnxruntime as ort

        avail = set(ort.get_available_providers())
    except Exception:
        return None
    for candidate in (
        "DmlExecutionProvider",
        "OpenVINOExecutionProvider",
        "CUDAExecutionProvider",
    ):
        if candidate in avail:
            return candidate
    return None


def diagnose_enhance_decoding() -> tuple[bool, str]:
    """Check whether Enhance Decoding (GPU hwaccel + GPU OCR) works cleanly without crashing.

    Returns (ok, detail_message). Runs GPU OCR probing in an isolated subprocess so
    any native C++ driver segfault (e.g. Mesa Rusticl OpenCL) is caught safely.
    """
    import subprocess
    import sys

    gpu_provider = detect_best_gpu_provider()
    if gpu_provider is None:
        return False, "No compatible GPU OCR provider found (CPU only)."

    if gpu_provider == "OpenVINOExecutionProvider":
        code = (
            "import numpy as np, onnxruntime as ort; "
            "assert 'OpenVINOExecutionProvider' in ort.get_available_providers(); "
            "from rapidocr_onnxruntime import RapidOCR; "
            "e = RapidOCR(use_angle_cls=False, det_limit_side_len=320); "
            "ov = [('OpenVINOExecutionProvider', {'device_type': 'GPU'}), 'CPUExecutionProvider']; "
            "e.text_det.infer.session.set_providers(ov); "
            "e.text_det(np.zeros((64, 128, 3), dtype=np.uint8))"
        )
        try:
            res = subprocess.run(
                [sys.executable, "-c", code],
                capture_output=True,
                text=True,
                timeout=20,
            )
            if res.returncode == 0:
                return True, "Intel OpenVINO GPU ready."
            if res.returncode < 0:
                return (
                    False,
                    f"GPU driver segfault (signal {-res.returncode}, OpenCL/Rusticl). "
                    "Enhance Decoding disabled.",
                )
            err_line = (res.stderr or res.stdout or "").strip().splitlines()
            msg = err_line[-1] if err_line else f"exit code {res.returncode}"
            return False, f"OpenVINO GPU check failed: {msg}"
        except subprocess.TimeoutExpired:
            return False, "OpenVINO GPU check timed out. Enhance Decoding disabled."
        except Exception as exc:
            return False, f"OpenVINO GPU check error: {exc}"

    if gpu_provider == "DmlExecutionProvider":
        code = (
            "import numpy as np; "
            "from rapidocr_onnxruntime import RapidOCR; "
            "e = RapidOCR(use_angle_cls=False, det_limit_side_len=320, "
            "det_use_dml=True, rec_use_dml=True); "
            "e(np.zeros((64, 128, 3), dtype=np.uint8), use_cls=False)"
        )
        try:
            res = subprocess.run(
                [sys.executable, "-c", code],
                capture_output=True,
                text=True,
                timeout=20,
            )
            if res.returncode == 0:
                return True, "DirectML GPU ready."
            if res.returncode < 0:
                return False, f"DirectML driver crash (signal {-res.returncode})."
            return False, f"DirectML check failed (exit {res.returncode})."
        except Exception as exc:
            return False, f"DirectML check error: {exc}"

    return True, f"{provider_short_name(gpu_provider)} ready."


def _probe_openvino_gpu_safe() -> bool:
    """Run a tiny isolated subprocess check to see if OpenVINO GPU works without crashing.

    Prevents Mesa Rusticl OpenCL segfaults from ever taking down the GUI process.
    """
    import subprocess
    import sys

    code = (
        "import numpy as np, onnxruntime as ort; "
        "assert 'OpenVINOExecutionProvider' in ort.get_available_providers(); "
        "from rapidocr_onnxruntime import RapidOCR; "
        "e = RapidOCR(use_angle_cls=False, det_limit_side_len=320); "
        "ov = [('OpenVINOExecutionProvider', {'device_type': 'GPU'}), 'CPUExecutionProvider']; "
        "e.text_det.infer.session.set_providers(ov); "
        "e.text_det(np.zeros((64, 128, 3), dtype=np.uint8))"
    )
    try:
        res = subprocess.run(
            [sys.executable, "-c", code],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=15,
        )
        return res.returncode == 0
    except Exception:
        return False


def provider_short_name(provider: str | None) -> str:
    return {
        "DmlExecutionProvider": "DirectML",
        "OpenVINOExecutionProvider": "OpenVINO",
        "OpenVINO_HYBRID": "OV-GPU+CPU",
        "CUDAExecutionProvider": "CUDA",
        "CPUExecutionProvider": "CPU",
        None: "CPU",
    }.get(provider, "CPU")


class RapidOCREngine:
    """Lazy-loading RapidOCR engine with optional GPU acceleration and OpenCC conversion."""

    def __init__(
        self,
        *,
        script_mode: ScriptMode = ScriptMode.AUTO,
        custom_rec_model_path: str = "",
        custom_rec_keys_path: str = "",
        enhance_decoding: bool = False,
    ) -> None:
        self.script_mode = script_mode
        self.custom_rec_model_path = custom_rec_model_path.strip()
        self.custom_rec_keys_path = custom_rec_keys_path.strip()
        self.enhance_decoding = enhance_decoding
        self._engine: Any = None
        self._converter: Any = None
        self.active_provider: str = "CPUExecutionProvider"

    @property
    def active_provider_label(self) -> str:
        return provider_short_name(self.active_provider)

    def _ensure_loaded(self) -> None:
        if self._engine is None:
            from rapidocr_onnxruntime import RapidOCR

            kwargs: dict[str, Any] = {}
            if self.custom_rec_model_path:
                kwargs["rec_model_path"] = self.custom_rec_model_path
            if self.custom_rec_keys_path:
                kwargs["rec_keys_path"] = self.custom_rec_keys_path
            # Keep angle classifier disabled for horizontal subtitles to save CPU time
            # Limit det_limit_side_len and CPU threads so low-end laptops stay cooler
            kwargs["use_angle_cls"] = False
            kwargs["det_limit_side_len"] = 640
            kwargs["intra_op_num_threads"] = 2

            gpu_provider = detect_best_gpu_provider() if self.enhance_decoding else None
            if gpu_provider == "DmlExecutionProvider":
                try:
                    self._engine = RapidOCR(**kwargs, det_use_dml=True, rec_use_dml=True)
                    self.active_provider = gpu_provider
                except Exception:
                    self._engine = RapidOCR(**kwargs)
                    self.active_provider = "CPUExecutionProvider"
            elif gpu_provider == "CUDAExecutionProvider":
                try:
                    self._engine = RapidOCR(**kwargs, det_use_cuda=True, rec_use_cuda=True)
                    self.active_provider = gpu_provider
                except Exception:
                    self._engine = RapidOCR(**kwargs)
                    self.active_provider = "CPUExecutionProvider"
            elif gpu_provider == "OpenVINOExecutionProvider":
                try:
                    engine = RapidOCR(**kwargs)
                    use_gpu_split = _probe_openvino_gpu_safe()
                    if use_gpu_split:
                        # True simultaneous CPU+GPU split: Detection on Intel GPU, Recognition on CPU
                        det_providers = [
                            ("OpenVINOExecutionProvider", {"device_type": "GPU"}),
                            "CPUExecutionProvider",
                        ]
                        rec_providers = [
                            ("OpenVINOExecutionProvider", {"device_type": "CPU"}),
                            "CPUExecutionProvider",
                        ]
                        self.active_provider = "OpenVINO_HYBRID"
                    else:
                        # Crash-proof fallback when Mesa Rusticl OpenCL lacks patched libclc:
                        # OpenVINO AVX2 CPU (~2.3x faster than vanilla ORT) + VA-API GPU decode
                        det_providers = [
                            ("OpenVINOExecutionProvider", {"device_type": "CPU"}),
                            "CPUExecutionProvider",
                        ]
                        rec_providers = det_providers
                        self.active_provider = gpu_provider

                    det_sess = getattr(getattr(engine.text_det, "infer", None), "session", None)
                    if det_sess is not None and hasattr(det_sess, "set_providers"):
                        det_sess.set_providers(det_providers)
                    rec_wrap = getattr(engine.text_rec, "session", None)
                    rec_sess = getattr(rec_wrap, "session", rec_wrap)
                    if rec_sess is not None and hasattr(rec_sess, "set_providers"):
                        rec_sess.set_providers(rec_providers)
                    self._engine = engine
                except Exception:
                    self._engine = RapidOCR(**kwargs)
                    self.active_provider = "CPUExecutionProvider"
            else:
                self._engine = RapidOCR(**kwargs)
                self.active_provider = "CPUExecutionProvider"

        if self._converter is None and self.script_mode != ScriptMode.AUTO:
            from opencc import OpenCC

            profile = "t2s" if self.script_mode == ScriptMode.SIMPLIFIED else "s2t"
            self._converter = OpenCC(profile)

    def recognize(self, image_bgr: np.ndarray) -> OCRResult:
        """Run OCR on a cropped subtitle ROI (BGR numpy array)."""
        self._ensure_loaded()
        raw_items, _elapse = self._engine(image_bgr, use_cls=False)
        result = assemble_lines(raw_items or [])
        if result.text and self._converter is not None:
            result = OCRResult(
                text=self._converter.convert(result.text),
                confidence=result.confidence,
            )
        return result
