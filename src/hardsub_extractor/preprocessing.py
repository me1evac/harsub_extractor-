"""Subtitle-aware preprocessing, white/yellow stroke mask gating, and change detection.

Designed specifically for hardcoded Chinese subtitles (white or yellow text with
a dark outline/shadow, centered near the bottom of 720p/1080p videos) so moving
backgrounds, feet, clothing, and foliage are ignored before OCR runs.
"""

from __future__ import annotations

import cv2
import numpy as np

from .models import ROIRect
from .native_bridge import (
    native_build_subtitle_mask,
    native_compute_sharpness,
    native_has_subtitle_like_content,
    native_measure_mask_change,
    native_measure_mask_change_stable,
)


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


def build_subtitle_mask(roi_bgr: np.ndarray) -> np.ndarray:
    """Extract a compact binary mask highlighting white/yellow outlined subtitle strokes.

    1. Detect bright neutral white text pixels AND saturated yellow text pixels.
    2. Require local dark-edge/outline contrast nearby (dilated dark-pixel neighborhood)
       so bright solid objects (white shirts, sky, bright floor, shoes/feet) are rejected!
    3. Resize to a compact strip (height=48, width<=240) so comparisons take microseconds.
    """
    native = native_build_subtitle_mask(roi_bgr)
    if native is not None:
        return native
    h, w = roi_bgr.shape[:2]
    sig_h = 48
    sig_w = max(48, min(240, int(round(w * (sig_h / max(1, h))))))
    small = cv2.resize(roi_bgr, (sig_w, sig_h), interpolation=cv2.INTER_AREA)

    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

    # White subtitle pixels: high luminance, low saturation
    white_mask = (hsv[:, :, 2] >= 180) & (hsv[:, :, 1] <= 75)
    # Yellow subtitle pixels: warm hue (15..42), moderate-high saturation & value
    yellow_mask = (
        (hsv[:, :, 0] >= 14)
        & (hsv[:, :, 0] <= 44)
        & (hsv[:, :, 1] >= 70)
        & (hsv[:, :, 2] >= 150)
    )
    bright = ((white_mask | yellow_mask).astype(np.uint8)) * 255

    # Dark outline / shadow pixels adjacent to subtitle strokes
    dark = (gray <= 110).astype(np.uint8) * 255
    k3 = np.ones((3, 3), dtype=np.uint8)
    dark_near = cv2.dilate(dark, k3, iterations=2)

    # Keep bright text strokes that sit near a dark outline/shadow
    return cv2.bitwise_and(bright, dark_near)


def has_subtitle_like_content(mask: np.ndarray, *, min_ratio: float = 0.004) -> bool:
    """Fast geometry check: reject blank frames and tiny stray blobs (e.g. feet edge)."""
    if mask.size == 0:
        return False
    native = native_has_subtitle_like_content(mask, min_ratio=min_ratio)
    if native is not None:
        return native
    nonzero = int(np.count_nonzero(mask))
    ratio = nonzero / float(mask.size)
    if ratio < min_ratio:
        return False
    # If an ROI is completely flooded with edges (>55%), it's likely a noisy scene cut
    if ratio > 0.55:
        return False
    # Require a minimum horizontal span across the subtitle strip (single shoe/pole is narrow)
    col_sums = np.sum(mask > 0, axis=0)
    active_cols = int(np.count_nonzero(col_sums >= 2))
    return active_cols >= max(6, int(mask.shape[1] * 0.04))


def measure_mask_change(prev_mask: np.ndarray | None, curr_mask: np.ndarray) -> float:
    """Compare two binary subtitle masks on a 0..100 scale (0 = identical, 100 = totally different).

    Uses symmetric difference normalized by union (1 - IoU) * 100 so moving background
    pixels NEVER cause false subtitle change triggers!
    """
    if prev_mask is None or prev_mask.shape != curr_mask.shape:
        return 100.0
    native = native_measure_mask_change(prev_mask, curr_mask)
    if native is not None:
        return native
    p_bool = prev_mask > 0
    c_bool = curr_mask > 0
    union = int(np.count_nonzero(p_bool | c_bool))
    if union == 0:
        return 0.0
    inter = int(np.count_nonzero(p_bool & c_bool))
    iou = inter / float(union)
    return (1.0 - iou) * 100.0


def measure_mask_change_stable(prev_mask: np.ndarray | None, curr_mask: np.ndarray) -> float:
    """Jitter-tolerant mask change (0..100) using 1px dilation to absorb codec noise."""
    if prev_mask is None or prev_mask.shape != curr_mask.shape:
        return 100.0
    native = native_measure_mask_change_stable(prev_mask, curr_mask)
    if native is not None:
        return native
    k3 = np.ones((3, 3), dtype=np.uint8)
    p_dil = cv2.dilate(prev_mask, k3, iterations=1) > 0
    c_dil = cv2.dilate(curr_mask, k3, iterations=1) > 0
    union = int(np.count_nonzero(p_dil | c_dil))
    if union == 0:
        return 0.0
    inter = int(np.count_nonzero(p_dil & c_dil))
    return (1.0 - (inter / float(union))) * 100.0


def compute_sharpness(roi_bgr: np.ndarray) -> float:
    """Variance of Laplacian sharpness metric to pick the cleanest frame of an event."""
    native = native_compute_sharpness(roi_bgr)
    if native is not None:
        return native
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (min(320, gray.shape[1]), min(64, gray.shape[0])), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(small, cv2.CV_64F).var())


# ------------------------------------------------------------------ Backwards-compatible helpers
def compute_diff_signature(roi_bgr: np.ndarray) -> np.ndarray:
    """Compact subtitle-mask signature used by tests and ±1-frame boundary refinement."""
    return build_subtitle_mask(roi_bgr)


def measure_change(prev_sig: np.ndarray | None, curr_sig: np.ndarray) -> float:
    """Return normalized difference score (0..255 compatible) between two signatures."""
    if prev_sig is None or prev_sig.shape != curr_sig.shape:
        return 255.0
    # Combine fast mask diff (robust against moving background) with pixel mean diff
    # when both masks are empty (supports pure grayscale synthetic tests too).
    if np.count_nonzero(prev_sig) == 0 and np.count_nonzero(curr_sig) == 0:
        return 0.0
    return float(np.mean(cv2.absdiff(prev_sig, curr_sig)))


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
    """Fast check for blank/non-subtitle ROI frames."""
    if sig.size == 0:
        return True
    return not has_subtitle_like_content(sig) and float(np.std(sig)) < std_threshold
