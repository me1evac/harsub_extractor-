"""Lightweight image preprocessing and ROI change detection."""

from __future__ import annotations

import cv2
import numpy as np

from .models import ROIRect


def crop_roi(frame: np.ndarray, roi: ROIRect) -> np.ndarray:
    """Crop frame to normalized ROI bounds."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = roi.to_pixels(w, h)
    return frame[y1:y2, x1:x2]


def resize_for_ocr(roi_bgr: np.ndarray, target_height: int) -> np.ndarray:
    """Downscale tall ROIs to keep CPU RapidOCR fast without hurting readability."""
    if target_height <= 0:
        return roi_bgr
    h, w = roi_bgr.shape[:2]
    if h <= target_height:
        return roi_bgr
    scale = target_height / float(h)
    new_w = max(16, int(round(w * scale)))
    return cv2.resize(roi_bgr, (new_w, target_height), interpolation=cv2.INTER_AREA)


def compute_diff_signature(roi_bgr: np.ndarray) -> np.ndarray:
    """Build a compact grayscale signature for fast frame-to-frame change detection.

    Resizing to a small strip (e.g. max width 240, fixed height 48) makes diffing
    take microseconds even on low-end CPUs and reduces noise from video compression.
    """
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    sig_h = 48
    sig_w = max(32, min(240, int(round(w * (sig_h / max(1, h))))))
    small = cv2.resize(gray, (sig_w, sig_h), interpolation=cv2.INTER_AREA)
    # Slight blur ignores 1px H.264 ringing / flicker
    return cv2.GaussianBlur(small, (3, 3), 0)


def measure_change(prev_sig: np.ndarray | None, curr_sig: np.ndarray) -> float:
    """Return mean absolute intensity difference (0..255) between two signatures."""
    if prev_sig is None or prev_sig.shape != curr_sig.shape:
        return 255.0
    diff = cv2.absdiff(prev_sig, curr_sig)
    return float(np.mean(diff))


def preprocess_for_ocr(
    roi_bgr: np.ndarray,
    *,
    target_height: int = 128,
    enhance_contrast: bool = False,
    binarize: bool = False,
) -> np.ndarray:
    """Prepare cropped ROI for RapidOCR."""
    img = resize_for_ocr(roi_bgr, target_height)
    if not enhance_contrast and not binarize:
        return img

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if enhance_contrast:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)

    if binarize:
        # Adaptive threshold helps with bright subtitles over busy backgrounds
        gray = cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            21,
            10,
        )

    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def is_likely_blank(sig: np.ndarray, std_threshold: float = 4.0) -> bool:
    """Fast check for completely flat/solid ROI frames (no text possible)."""
    return float(np.std(sig)) < std_threshold
