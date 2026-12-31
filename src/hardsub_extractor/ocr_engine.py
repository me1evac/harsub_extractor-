"""RapidOCR wrapper tuned for Simplified & Traditional Chinese subtitles.

Supports cross-vendor Windows GPU acceleration via ONNX Runtime DirectML
(Intel, AMD, NVIDIA) with strict provider verification (`session.get_providers()`),
per-model det/rec fallback, and optional speed guarding on older integrated GPUs.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .models import ScriptMode

_DML_PROVIDER = "DmlExecutionProvider"
_CUDA_PROVIDER = "CUDAExecutionProvider"
_OPENVINO_PROVIDER = "OpenVINOExecutionProvider"
_CPU_PROVIDER = "CPUExecutionProvider"


def find_local_ocr_models() -> tuple[str | None, str | None, str | None]:
    """Locate bundled PP-OCRv5 models inside frozen app or repo `models/`.

    Returns `(mobile_rec_path, server_rec_path, dict_path)`. Any missing item is `None`.
    """
    search_dirs: list[Path] = []
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        search_dirs.append(exe_dir / "models")
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            search_dirs.append(Path(meipass) / "models")
    repo_root = Path(__file__).resolve().parents[2]
    search_dirs.extend([repo_root / "models", Path.cwd() / "models"])

    mobile_rec: str | None = None
    server_rec: str | None = None
    dict_path: str | None = None
    for d in search_dirs:
        if not d.exists():
            continue
        if mobile_rec is None and (d / "PP-OCRv5_mobile_rec.onnx").exists():
            mobile_rec = str(d / "PP-OCRv5_mobile_rec.onnx")
        if server_rec is None and (d / "PP-OCRv5_server_rec.onnx").exists():
            server_rec = str(d / "PP-OCRv5_server_rec.onnx")
        if dict_path is None and (d / "ppocrv5_dict.txt").exists():
            dict_path = str(d / "ppocrv5_dict.txt")
    return mobile_rec, server_rec, dict_path


@dataclass
class OCRResult:
    """Combined multi-line OCR output for a single frame."""

    text: str
    confidence: float


@dataclass
class EnhanceDiagnostics:
    """Verified GPU decode + GPU OCR capability report."""

    ok: bool
    decode_gpu: bool
    decode_label: str
    ocr_gpu: bool
    ocr_label: str
    det_provider: str
    rec_provider: str
    detail: str
    use_gpu_det: bool = False
    use_gpu_rec: bool = False

    @property
    def accel_label(self) -> str:
        if not self.decode_gpu and not self.ocr_gpu:
            return "CPU"
        return f"{self.decode_label} + {self.ocr_label}"


def _box_center_y(box: Any) -> float:
    return sum(float(pt[1]) for pt in box) / max(1, len(box))


def _box_left_x(box: Any) -> float:
    return min(float(pt[0]) for pt in box)


_EDGE_PUNCT = set("？?！!。，,.、；：…～~·\"'()（）[]【】")


def _box_top_y(box: Any) -> float:
    return min(float(pt[1]) for pt in box)


def _core_palette_edge_ratios(
    roi_bgr: np.ndarray,
    chars: list[str],
    word_boxes: list[Any],
) -> list[float] | None:
    """Measure how well each character patch matches the line's interior foreground Lab color.

    Adapts per line so any subtitle color (white, yellow, cyan, etc.) works without
    hardcoded color assumptions, exposing non-subtitle clothing edges (e.g. orange robes).
    """
    if roi_bgr is None or roi_bgr.size == 0 or len(word_boxes) != len(chars):
        return None
    non_punct_idx = [i for i, c in enumerate(chars) if c not in _EDGE_PUNCT]
    if len(non_punct_idx) < 3:
        return None
    try:
        import cv2

        h, w = roi_bgr.shape[:2]
        lab = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        all_xs = [int(pt[0]) for wb in word_boxes for pt in wb]
        all_ys = [int(pt[1]) for wb in word_boxes for pt in wb]
        if not all_xs or not all_ys:
            return None
        bx1, bx2 = max(0, min(all_xs)), min(w, max(all_xs))
        by1, by2 = max(0, min(all_ys)), min(h, max(all_ys))
        if bx2 <= bx1 or by2 <= by1:
            return None

        border_pts = []
        if by1 > 1:
            border_pts.append(lab[max(0, by1 - 2) : by1, bx1:bx2].reshape(-1, 3))
        if by2 < h - 1:
            border_pts.append(lab[by2 : min(h, by2 + 2), bx1:bx2].reshape(-1, 3))
        bg_med = (
            np.median(np.vstack(border_pts), axis=0)
            if border_pts
            else np.median(lab[by1:by2, bx1:bx2].reshape(-1, 3), axis=0)
        )

        core_pts = []
        for idx in non_punct_idx[1:-1]:
            wb = word_boxes[idx]
            xs = [int(p[0]) for p in wb]
            ys = [int(p[1]) for p in wb]
            px1, px2 = max(0, min(xs)), min(w, max(xs))
            py1, py2 = max(0, min(ys)), min(h, max(ys))
            if px2 <= px1 or py2 <= py1:
                continue
            p = lab[py1:py2, px1:px2].reshape(-1, 3)
            d_bg = np.linalg.norm(p - bg_med, axis=1)
            thr = max(25.0, float(np.percentile(d_bg, 78)))
            sel = p[d_bg >= thr]
            if len(sel) > 0:
                core_pts.append(sel)
        if not core_pts:
            return None
        stacked = np.vstack(core_pts)
        if len(stacked) < 10:
            return None
        fg_med = np.median(stacked, axis=0)

        ratios = [1.0] * len(chars)
        for i in non_punct_idx:
            wb = word_boxes[i]
            xs = [int(p[0]) for p in wb]
            ys = [int(p[1]) for p in wb]
            px1, px2 = max(0, min(xs)), min(w, max(xs))
            py1, py2 = max(0, min(ys)), min(h, max(ys))
            if px2 <= px1 or py2 <= py1:
                ratios[i] = 0.0
                continue
            p = lab[py1:py2, px1:px2].reshape(-1, 3)
            d_fg = np.linalg.norm(p - fg_med, axis=1)
            ratios[i] = float(np.mean(d_fg <= 45.0))
        return ratios
    except Exception:
        return None


def _refine_box_from_word_scores(
    text: str,
    score: float,
    chars: list[str] | None,
    char_scores: list[float] | None,
    *,
    word_boxes: list[Any] | None = None,
    roi_bgr: np.ndarray | None = None,
) -> tuple[str, float]:
    """Use per-character CTC scores & core-palette match to trim character-art edge leaks."""
    if not chars or not char_scores or len(chars) != len(char_scores) or len(chars) < 2:
        return text, score

    c_list = [str(c) for c in chars]
    s_list = [float(s) for s in char_scores]
    cjk_count = sum(1 for ch in c_list if "\u4e00" <= ch <= "\u9fff")
    non_punct_idx = [i for i, ch in enumerate(c_list) if ch not in _EDGE_PUNCT]

    palette_ratios = (
        _core_palette_edge_ratios(roi_bgr, c_list, word_boxes)
        if (roi_bgr is not None and word_boxes is not None)
        else None
    )
    core_palette_med = 0.0
    if palette_ratios is not None and len(non_punct_idx) >= 3:
        core_r = [palette_ratios[i] for i in non_punct_idx[1:-1]]
        core_palette_med = float(np.median(core_r)) if core_r else 0.0

    trimmed = False
    if cjk_count >= 2 and len(non_punct_idx) >= 3:
        core_scores = [s_list[i] for i in non_punct_idx[1:-1]]
        core_mean = sum(core_scores) / max(1, len(core_scores))
        # Trim up to 2 extreme low-confidence (<0.30) or color-mismatched (<0.04) start chars.
        trim_steps = 0
        while (
            trim_steps < 2
            and len(c_list) >= 3
            and c_list[0] not in _EDGE_PUNCT
            and sum(1 for ch in c_list[1:] if "\u4e00" <= ch <= "\u9fff") >= 2
            and (
                (core_mean >= 0.75 and s_list[0] < 0.30)
                or (
                    palette_ratios is not None
                    and core_palette_med >= 0.12
                    and palette_ratios[0] < 0.04
                )
            )
        ):
            c_list.pop(0)
            s_list.pop(0)
            if palette_ratios is not None:
                palette_ratios.pop(0)
            trimmed = True
            trim_steps += 1

        # Same check for a spurious trailing non-punctuation character before any punctuation.
        last_np = max(
            (i for i, ch in enumerate(c_list) if ch not in _EDGE_PUNCT),
            default=-1,
        )
        if (
            last_np >= 2
            and sum(1 for ch in c_list[:last_np] if "\u4e00" <= ch <= "\u9fff") >= 2
            and (
                (core_mean >= 0.75 and s_list[last_np] < 0.30)
                or (
                    palette_ratios is not None
                    and core_palette_med >= 0.12
                    and palette_ratios[last_np] < 0.04
                )
            )
        ):
            c_list.pop(last_np)
            s_list.pop(last_np)
            if palette_ratios is not None:
                palette_ratios.pop(last_np)
            trimmed = True

    out_text = "".join(c_list).strip() if trimmed else text
    out_score = (sum(s_list) / max(1, len(s_list))) if trimmed else score

    # Cap score if an edge character is suspicious so Pass 2 / Review audits it.
    rem_np = [s_list[i] for i, ch in enumerate(c_list) if ch not in _EDGE_PUNCT]
    if len(rem_np) >= 2:
        min_edge = min(rem_np[0], rem_np[-1])
        if min_edge < 0.48:
            out_score = min(out_score, round(min(0.78, min_edge + 0.32), 4))
        elif min_edge < 0.60:
            out_score = min(out_score, 0.84)

    return out_text, out_score


def assemble_lines(
    raw_items: list[Any],
    *,
    roi_height: int | None = None,
    roi_bgr: np.ndarray | None = None,
) -> OCRResult:
    """Sort RapidOCR boxes top-to-bottom, left-to-right and join into subtitle text.

    Handles both single-line and two-line hard subtitles cleanly.
    """
    if not raw_items:
        return OCRResult(text="", confidence=0.0)

    from .postprocess import is_hallucinated_non_cjk, is_watermark_text

    parsed: list[tuple[float, float, float, float, str, float]] = []
    for item in raw_items:
        if not item or len(item) < 3:
            continue
        box, text, score = item[0], str(item[1]).strip(), float(item[2])
        if not text:
            continue
        # Drop boilerplate copyright watermark boxes before line assembly.
        if is_watermark_text(text):
            continue
        if len(item) >= 6:
            text, score = _refine_box_from_word_scores(
                text,
                score,
                item[4],
                item[5],
                word_boxes=item[3],
                roi_bgr=roi_bgr,
            )
            if not text:
                continue
        ys = [float(pt[1]) for pt in box]
        height = max(1.0, max(ys) - min(ys))
        parsed.append(
            (_box_center_y(box), _box_left_x(box), _box_top_y(box), height, text, score)
        )

    if not parsed:
        return OCRResult(text="", confidence=0.0)

    parsed.sort(key=lambda t: t[0])

    lines: list[list[tuple[float, float, float, float, str, float]]] = []
    for entry in parsed:
        cy, _, _, height, _, _ = entry
        if not lines:
            lines.append([entry])
            continue
        prev_cy = lines[-1][0][0]
        prev_h = lines[-1][0][3]
        if abs(cy - prev_cy) <= max(height, prev_h) * 0.55:
            lines[-1].append(entry)
        else:
            lines.append([entry])

    assembled: list[tuple[str, float, float, float]] = []  # (text, min_top_y, weight_sum, char_len)
    for line in lines:
        line.sort(key=lambda t: t[1])
        # Drop isolated non-CJK noise boxes (e.g. 'a', 'VV') when CJK boxes exist on the frame.
        if len(line) > 1:
            has_cjk_box = any(any("\u4e00" <= ch <= "\u9fff" for ch in t[4]) for t in line)
            if has_cjk_box:
                line = [
                    t
                    for t in line
                    if not is_hallucinated_non_cjk(t[4])
                ]
        if not line:
            continue
        # Join adjacent boxes cleanly: no forced space between CJK characters.
        parts: list[str] = []
        w_sum = 0.0
        c_len = 0
        min_top_y = min(t[2] for t in line)
        for idx, t in enumerate(line):
            seg = t[4]
            if idx > 0 and parts:
                prev_ch = parts[-1][-1]
                cur_ch = seg[0]
                if prev_ch.isascii() and prev_ch.isalnum() and cur_ch.isascii() and cur_ch.isalnum():
                    parts.append(" ")
            parts.append(seg)
            w = max(1, len(seg))
            w_sum += t[5] * w
            c_len += w
        line_text = "".join(parts).strip()
        if line_text:
            assembled.append((line_text, min_top_y, w_sum, c_len))

    if not assembled:
        return OCRResult(text="", confidence=0.0)

    # When multiple vertical lines exist and at least one is real CJK dialogue (>=2 chars),
    # drop standalone hallucinated ASCII lines ('VV', 'A') and single-char top-edge clutter ('红').
    if len(assembled) > 1:
        has_cjk_main = any(
            sum(1 for ch in lt if "\u4e00" <= ch <= "\u9fff") >= 2
            for lt, _, _, _ in assembled
        )
        if has_cjk_main:
            top_thresh = max(6.0, float(roi_height or 80) * 0.09)
            filtered = [
                row
                for i, row in enumerate(assembled)
                if not is_hallucinated_non_cjk(row[0])
                and not (i == 0 and len(row[0]) <= 1 and row[1] <= top_thresh)
            ]
            if filtered:
                assembled = filtered

    joined_lines = [row[0] for row in assembled]
    weighted_sum = sum(row[2] for row in assembled)
    total_chars = sum(row[3] for row in assembled)

    return OCRResult(
        text="\n".join(joined_lines),
        confidence=(weighted_sum / max(1, total_chars)),
    )


def detect_best_gpu_provider() -> str | None:
    """Return the highest-priority GPU execution provider reported by ONNX Runtime.

    Note: `get_available_providers()` only advertises compiled providers; callers
    must verify the bound provider with `session.get_providers()[0]` and a test run.
    """
    try:
        import onnxruntime as ort

        avail = set(ort.get_available_providers())
    except Exception:
        return None
    for candidate in (_DML_PROVIDER, _CUDA_PROVIDER, _OPENVINO_PROVIDER):
        if candidate in avail:
            return candidate
    return None


def provider_short_name(provider: str | None) -> str:
    return {
        _DML_PROVIDER: "DirectML",
        _CUDA_PROVIDER: "CUDA",
        _OPENVINO_PROVIDER: "OpenVINO",
        _CPU_PROVIDER: "CPU",
        None: "CPU",
    }.get(provider, "CPU")


def format_ocr_provider_label(det_provider: str, rec_provider: str) -> str:
    """Build a compact label reflecting the real per-model active providers."""
    if det_provider == rec_provider:
        return provider_short_name(det_provider)
    det_s = {
        _DML_PROVIDER: "DML",
        _CUDA_PROVIDER: "CUDA",
        _OPENVINO_PROVIDER: "OV",
        _CPU_PROVIDER: "CPU",
    }.get(det_provider, "CPU")
    rec_s = {
        _DML_PROVIDER: "DML",
        _CUDA_PROVIDER: "CUDA",
        _OPENVINO_PROVIDER: "OV",
        _CPU_PROVIDER: "CPU",
    }.get(rec_provider, "CPU")
    if rec_s == "CPU":
        return f"{det_s}-det+CPU"
    if det_s == "CPU":
        return f"CPU+{rec_s}-rec"
    return f"{det_s}+{rec_s}"


def _build_session_options(provider: str, intra_op_num_threads: int = 2) -> Any:
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.log_severity_level = 4
    so.enable_cpu_mem_arena = False
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if provider == _DML_PROVIDER:
        # Microsoft DirectML requirement for stability & lower memory spikes.
        so.enable_mem_pattern = False
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    else:
        so.intra_op_num_threads = max(1, int(intra_op_num_threads))
    return so


def _provider_spec(provider: str) -> list[Any]:
    if provider == _OPENVINO_PROVIDER:
        return [(_OPENVINO_PROVIDER, {"device_type": "GPU"}), _CPU_PROVIDER]
    if provider == _CPU_PROVIDER:
        return [_CPU_PROVIDER]
    return [provider, _CPU_PROVIDER]


def create_verified_session(
    model_path: str,
    provider: str,
    *,
    sample_shape: tuple[int, ...] | None = None,
    intra_op_num_threads: int = 2,
) -> tuple[Any, str, str]:
    """Create an ORT session and verify its ACTUAL bound provider.

    Returns (session, actual_primary_provider, error_message).
    """
    import onnxruntime as ort

    so = _build_session_options(provider, intra_op_num_threads=intra_op_num_threads)
    try:
        sess = ort.InferenceSession(
            model_path,
            sess_options=so,
            providers=_provider_spec(provider),
        )
        bound = sess.get_providers()
        actual = bound[0] if bound else _CPU_PROVIDER
        if provider != _CPU_PROVIDER and actual != provider:
            return (
                sess,
                actual,
                f"{provider_short_name(provider)} unavailable (fell back to {provider_short_name(actual)}).",
            )
        if sample_shape is not None:
            in_name = sess.get_inputs()[0].name
            dummy = np.zeros(sample_shape, dtype=np.float32)
            sess.run(None, {in_name: dummy})
        return sess, actual, ""
    except Exception as exc:
        return None, _CPU_PROVIDER, str(exc)


def _get_session_wrapper(component: Any) -> Any:
    """Return RapidOCR's OrtInferSession wrapper for det (`infer`) or rec (`session`)."""
    wrap = getattr(component, "infer", None)
    if wrap is not None and hasattr(wrap, "session"):
        return wrap
    wrap = getattr(component, "session", None)
    if wrap is not None and hasattr(wrap, "session"):
        return wrap
    return None


def _get_model_path(wrap: Any) -> str | None:
    if wrap is None:
        return None
    sess = getattr(wrap, "session", None)
    if sess is None:
        return None
    path = getattr(sess, "_model_path", None)
    return str(path) if path else None


def _bench_session(sess: Any, sample_shape: tuple[int, ...], runs: int = 3) -> float:
    """Return average warm inference time in milliseconds."""
    in_name = sess.get_inputs()[0].name
    dummy = np.zeros(sample_shape, dtype=np.float32)
    # Warm up once (shader compile already happened during verification).
    sess.run(None, {in_name: dummy})
    t0 = time.perf_counter()
    for _ in range(max(1, runs)):
        sess.run(None, {in_name: dummy})
    return ((time.perf_counter() - t0) / max(1, runs)) * 1000.0


def _probe_ocr_in_process() -> dict[str, Any]:
    """Verify GPU OCR providers per model (det & rec) and guard against slower iGPUs."""
    provider = detect_best_gpu_provider()
    result: dict[str, Any] = {
        "ocr_gpu": False,
        "det_provider": _CPU_PROVIDER,
        "rec_provider": _CPU_PROVIDER,
        "use_gpu_det": False,
        "use_gpu_rec": False,
        "ocr_label": "CPU",
        "detail": "No compatible GPU OCR provider found (CPU only).",
    }
    if provider is None:
        return result

    try:
        from rapidocr_onnxruntime import RapidOCR

        mobile_rec, _server_rec, dict_path = find_local_ocr_models()
        kwargs: dict[str, Any] = {
            "use_angle_cls": False,
            "det_limit_side_len": 640,
            "det_limit_type": "max",
            "intra_op_num_threads": 2,
        }
        if mobile_rec and dict_path:
            kwargs["rec_model_path"] = mobile_rec
            kwargs["rec_keys_path"] = dict_path
        engine = RapidOCR(**kwargs)
    except Exception as exc:
        result["detail"] = f"RapidOCR init failed: {exc}"
        return result

    det_wrap = _get_session_wrapper(getattr(engine, "text_det", None))
    rec_wrap = _get_session_wrapper(getattr(engine, "text_rec", None))
    det_path = _get_model_path(det_wrap)
    rec_path = _get_model_path(rec_wrap)

    notes: list[str] = []
    det_shape = (1, 3, 96, 512)
    rec_shape = (1, 3, 48, 320)

    det_prov = _CPU_PROVIDER
    rec_prov = _CPU_PROVIDER
    use_gpu_det = False
    use_gpu_rec = False

    for role, model_path, shape in (
        ("det", det_path, det_shape),
        ("rec", rec_path, rec_shape),
    ):
        if not model_path:
            notes.append(f"{role}: model path unavailable")
            continue
        gpu_sess, actual, err = create_verified_session(
            model_path,
            provider,
            sample_shape=shape,
        )
        if gpu_sess is None or actual != provider:
            notes.append(f"{role}: {err or 'fell back to CPU'}")
            continue

        # Speed auto-guard: compare warm GPU vs warm CPU so older iGPUs don't get slower.
        cpu_sess = det_wrap.session if role == "det" else rec_wrap.session
        try:
            gpu_ms = _bench_session(gpu_sess, shape, runs=3)
            cpu_ms = _bench_session(cpu_sess, shape, runs=3)
            if gpu_ms > cpu_ms * 1.15:
                notes.append(
                    f"{role}: {provider_short_name(provider)} slower ({gpu_ms:.0f}ms vs CPU {cpu_ms:.0f}ms), kept on CPU"
                )
                continue
            notes.append(
                f"{role}: {provider_short_name(provider)} {gpu_ms:.0f}ms vs CPU {cpu_ms:.0f}ms"
            )
        except Exception as exc:
            notes.append(f"{role}: benchmark skipped ({exc})")

        if role == "det":
            det_prov = actual
            use_gpu_det = True
        else:
            rec_prov = actual
            use_gpu_rec = True

    result.update(
        {
            "ocr_gpu": det_prov != _CPU_PROVIDER or rec_prov != _CPU_PROVIDER,
            "det_provider": det_prov,
            "rec_provider": rec_prov,
            "use_gpu_det": use_gpu_det,
            "use_gpu_rec": use_gpu_rec,
            "ocr_label": format_ocr_provider_label(det_prov, rec_prov),
            "detail": "; ".join(notes) if notes else f"{provider_short_name(provider)} ready.",
        }
    )
    return result


def _probe_ocr_safe(timeout_sec: int = 55) -> dict[str, Any]:
    """Run OCR GPU probe in an isolated subprocess (both source and frozen builds)."""
    if getattr(sys, "frozen", False):
        cmd = [sys.executable, "--probe-ocr"]
    else:
        code = (
            "import json; "
            "from hardsub_extractor.ocr_engine import _probe_ocr_in_process; "
            "print('__PROBE_JSON__' + json.dumps(_probe_ocr_in_process()))"
        )
        cmd = [sys.executable, "-c", code]
    try:
        res = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
        )
        if res.returncode < 0:
            return {
                "ocr_gpu": False,
                "det_provider": _CPU_PROVIDER,
                "rec_provider": _CPU_PROVIDER,
                "use_gpu_det": False,
                "use_gpu_rec": False,
                "ocr_label": "CPU",
                "detail": f"GPU OCR driver crashed (signal {-res.returncode}), using CPU.",
            }
        for line in reversed((res.stdout or "").splitlines()):
            if line.startswith("__PROBE_JSON__"):
                return json.loads(line[len("__PROBE_JSON__") :])
        err_tail = (res.stderr or res.stdout or "").strip().splitlines()
        msg = err_tail[-1] if err_tail else f"exit code {res.returncode}"
        return {
            "ocr_gpu": False,
            "det_provider": _CPU_PROVIDER,
            "rec_provider": _CPU_PROVIDER,
            "use_gpu_det": False,
            "use_gpu_rec": False,
            "ocr_label": "CPU",
            "detail": f"GPU OCR probe failed: {msg}",
        }
    except subprocess.TimeoutExpired:
        return {
            "ocr_gpu": False,
            "det_provider": _CPU_PROVIDER,
            "rec_provider": _CPU_PROVIDER,
            "use_gpu_det": False,
            "use_gpu_rec": False,
            "ocr_label": "CPU",
            "detail": "GPU OCR probe timed out (shader compile), using CPU.",
        }
    except Exception as exc:
        return {
            "ocr_gpu": False,
            "det_provider": _CPU_PROVIDER,
            "rec_provider": _CPU_PROVIDER,
            "use_gpu_det": False,
            "use_gpu_rec": False,
            "ocr_label": "CPU",
            "detail": f"GPU OCR probe error: {exc}",
        }


def diagnose_enhance_decoding_full() -> EnhanceDiagnostics:
    """Verify both GPU video decode (FFmpeg) and GPU OCR (per-model DirectML/etc.)."""
    from .pipeline import diagnose_hwaccel_decode

    dec_ok, dec_label, dec_detail = diagnose_hwaccel_decode()
    ocr_info = _probe_ocr_safe()

    ocr_gpu = bool(ocr_info.get("ocr_gpu", False))
    ocr_label = str(ocr_info.get("ocr_label", "CPU"))
    det_provider = str(ocr_info.get("det_provider", _CPU_PROVIDER))
    rec_provider = str(ocr_info.get("rec_provider", _CPU_PROVIDER))
    use_gpu_det = bool(ocr_info.get("use_gpu_det", False))
    use_gpu_rec = bool(ocr_info.get("use_gpu_rec", False))
    ocr_detail = str(ocr_info.get("detail", ""))

    ok = dec_ok or ocr_gpu
    detail = f"Decode: {dec_detail} | OCR: {ocr_detail}"
    return EnhanceDiagnostics(
        ok=ok,
        decode_gpu=dec_ok,
        decode_label=dec_label if dec_ok else "CPU",
        ocr_gpu=ocr_gpu,
        ocr_label=ocr_label,
        det_provider=det_provider,
        rec_provider=rec_provider,
        detail=detail,
        use_gpu_det=use_gpu_det,
        use_gpu_rec=use_gpu_rec,
    )


def diagnose_enhance_decoding() -> tuple[bool, str]:
    """Backward-compatible wrapper returning `(ok, human_readable_message)`."""
    diag = diagnose_enhance_decoding_full()
    if diag.ok:
        return True, f"{diag.accel_label} — {diag.detail}"
    return False, diag.detail


class RapidOCREngine:
    """Lazy-loading RapidOCR engine with verified per-model GPU acceleration and OpenCC."""

    def __init__(
        self,
        *,
        script_mode: ScriptMode = ScriptMode.AUTO,
        custom_rec_model_path: str = "",
        custom_rec_keys_path: str = "",
        enhance_decoding: bool = False,
        use_gpu_det: bool = True,
        use_gpu_rec: bool = True,
        intra_op_num_threads: int = 2,
        text_score: float = 0.40,
    ) -> None:
        self.script_mode = script_mode
        self.custom_rec_model_path = custom_rec_model_path.strip()
        self.custom_rec_keys_path = custom_rec_keys_path.strip()
        self.enhance_decoding = enhance_decoding
        self.use_gpu_det = use_gpu_det
        self.use_gpu_rec = use_gpu_rec
        self.intra_op_num_threads = max(1, int(intra_op_num_threads))
        self.text_score = max(0.05, min(0.95, float(text_score)))
        self._engine: Any = None
        self._fallback_engine: Any = None
        self._fallback_rec_path: str | None = None
        self._fallback_dict_path: str | None = None
        self._fallback_conf_threshold: float = 0.88
        self._converter: Any = None
        self.det_provider: str = _CPU_PROVIDER
        self.rec_provider: str = _CPU_PROVIDER
        self.active_provider: str = _CPU_PROVIDER

    @property
    def active_provider_label(self) -> str:
        return format_ocr_provider_label(self.det_provider, self.rec_provider)

    def _try_bind_gpu(self, component: Any, provider: str, sample_shape: tuple[int, ...]) -> str:
        wrap = _get_session_wrapper(component)
        model_path = _get_model_path(wrap)
        if wrap is None or not model_path:
            return _CPU_PROVIDER
        sess, actual, _err = create_verified_session(
            model_path,
            provider,
            sample_shape=sample_shape,
        )
        if sess is not None and actual == provider:
            wrap.session = sess
            return actual
        return _CPU_PROVIDER

    def _ensure_loaded(self) -> None:
        if self._engine is None:
            from rapidocr_onnxruntime import RapidOCR

            kwargs: dict[str, Any] = {
                "use_angle_cls": False,
                # limit_type='max' avoids upscaling short subtitle strips (10-20x faster!).
                "det_limit_side_len": 640,
                "det_limit_type": "max",
                "intra_op_num_threads": self.intra_op_num_threads,
                # Lower upstream threshold so our two-tier [0.40, 0.80) review band actually receives detections!
                "text_score": self.text_score,
            }
            mobile_rec, server_rec, dict_path = find_local_ocr_models()
            if self.custom_rec_model_path:
                kwargs["rec_model_path"] = self.custom_rec_model_path
                if self.custom_rec_keys_path:
                    kwargs["rec_keys_path"] = self.custom_rec_keys_path
            elif mobile_rec and dict_path:
                # PP-OCRv5 has an 18,383-char dict (fixes rare chars like '蝼' missing in v4!).
                kwargs["rec_model_path"] = mobile_rec
                kwargs["rec_keys_path"] = dict_path
                if server_rec:
                    self._fallback_rec_path = server_rec
                    self._fallback_dict_path = dict_path
            elif self.custom_rec_keys_path:
                kwargs["rec_keys_path"] = self.custom_rec_keys_path

            engine = RapidOCR(**kwargs)
            det_prov = _CPU_PROVIDER
            rec_prov = _CPU_PROVIDER

            if self.enhance_decoding:
                gpu_provider = detect_best_gpu_provider()
                if gpu_provider is not None:
                    if self.use_gpu_det:
                        det_prov = self._try_bind_gpu(
                            getattr(engine, "text_det", None),
                            gpu_provider,
                            (1, 3, 96, 512),
                        )
                    if self.use_gpu_rec:
                        rec_prov = self._try_bind_gpu(
                            getattr(engine, "text_rec", None),
                            gpu_provider,
                            (1, 3, 48, 320),
                        )

            self._engine = engine
            self.det_provider = det_prov
            self.rec_provider = rec_prov
            self.active_provider = (
                det_prov if det_prov != _CPU_PROVIDER else rec_prov
            )

        if self._converter is None and self.script_mode != ScriptMode.AUTO:
            from opencc import OpenCC

            profile = "t2s" if self.script_mode == ScriptMode.SIMPLIFIED else "s2t"
            self._converter = OpenCC(profile)

    def _resolve_fallback_paths(self) -> tuple[str | None, str | None]:
        if self._fallback_rec_path and self._fallback_dict_path:
            return self._fallback_rec_path, self._fallback_dict_path
        if self.custom_rec_model_path:
            return None, None
        _mobile_rec, server_rec, dict_path = find_local_ocr_models()
        if server_rec and dict_path:
            self._fallback_rec_path = server_rec
            self._fallback_dict_path = dict_path
            return server_rec, dict_path
        return None, None

    def _ensure_converter_loaded(self) -> None:
        if self._converter is None and self.script_mode != ScriptMode.AUTO:
            from opencc import OpenCC

            profile = "t2s" if self.script_mode == ScriptMode.SIMPLIFIED else "s2t"
            self._converter = OpenCC(profile)

    def _ensure_fallback_loaded(self) -> Any:
        rec_path, dict_path = self._resolve_fallback_paths()
        if self._fallback_engine is None and rec_path and dict_path:
            from rapidocr_onnxruntime import RapidOCR

            self._fallback_engine = RapidOCR(
                use_angle_cls=False,
                det_limit_side_len=640,
                det_limit_type="max",
                intra_op_num_threads=max(1, self.intra_op_num_threads),
                text_score=self.text_score,
                rec_model_path=rec_path,
                rec_keys_path=dict_path,
            )
            if self.enhance_decoding:
                gpu_provider = detect_best_gpu_provider()
                if gpu_provider is not None:
                    if self.use_gpu_det:
                        self._try_bind_gpu(
                            getattr(self._fallback_engine, "text_det", None),
                            gpu_provider,
                            (1, 3, 96, 512),
                        )
                    if self.use_gpu_rec:
                        self._try_bind_gpu(
                            getattr(self._fallback_engine, "text_rec", None),
                            gpu_provider,
                            (1, 3, 48, 320),
                        )
        return self._fallback_engine

    def has_server_fallback(self) -> bool:
        """Return True if PP-OCRv5 server recognition model is available for Pass 2."""
        rec_path, dict_path = self._resolve_fallback_paths()
        return bool(rec_path and dict_path)

    @staticmethod
    def _call_engine(engine: Any, image_bgr: np.ndarray) -> OCRResult:
        try:
            items, _ = engine(image_bgr, use_cls=False, return_word_box=True)
        except TypeError:
            items, _ = engine(image_bgr, use_cls=False)
        roi_h = image_bgr.shape[0] if image_bgr is not None and image_bgr.size > 0 else None
        res = assemble_lines(items or [], roi_height=roi_h, roi_bgr=image_bgr)
        if not res.text and image_bgr.size > 0:
            import cv2

            padded = cv2.copyMakeBorder(image_bgr, 12, 12, 12, 12, cv2.BORDER_REPLICATE)
            try:
                pad_items, _ = engine(padded, use_cls=False, return_word_box=True)
            except TypeError:
                pad_items, _ = engine(padded, use_cls=False)
            res = assemble_lines(pad_items or [], roi_height=padded.shape[0], roi_bgr=padded)
        return res

    def verify_with_server(self, image_bgr: np.ndarray) -> OCRResult | None:
        """Run the high-accuracy PP-OCRv5 server model on a single hard crop (Pass 2)."""
        rec_path, _dict_path = self._resolve_fallback_paths()
        if not rec_path:
            return None
        self._ensure_converter_loaded()
        fb = self._ensure_fallback_loaded()
        if fb is None:
            return None
        fb_res = self._call_engine(fb, image_bgr)
        if fb_res.text and self._converter is not None:
            fb_res = OCRResult(
                text=self._converter.convert(fb_res.text),
                confidence=fb_res.confidence,
            )
        return fb_res if fb_res.text else None

    def recognize(
        self,
        image_bgr: np.ndarray,
        *,
        allow_fallback: bool = True,
    ) -> OCRResult:
        """Run OCR on a cropped subtitle ROI (BGR numpy array).

        Uses PP-OCRv5 mobile (18,383-char dict) when installed, retries with border
        padding if tight crops yield no detection, and (when `allow_fallback=True`)
        re-verifies low-confidence lines with PP-OCRv5 server. The extraction pipeline
        passes `allow_fallback=False` in Pass 1 and calls `verify_with_server()` only
        once per low-confidence merged segment in Pass 2.
        """
        self._ensure_loaded()
        result = self._call_engine(self._engine, image_bgr)

        # Two-stage cascade (inline only when caller asks for it directly).
        if (
            allow_fallback
            and self._fallback_rec_path
            and (not result.text or result.confidence < self._fallback_conf_threshold)
        ):
            fb = self._ensure_fallback_loaded()
            if fb is not None:
                fb_res = self._call_engine(fb, image_bgr)
                if fb_res.text and (
                    not result.text
                    or fb_res.confidence >= max(0.35, result.confidence - 0.15)
                ):
                    result = fb_res

        if result.text and self._converter is not None:
            result = OCRResult(
                text=self._converter.convert(result.text),
                confidence=result.confidence,
            )
        return result
