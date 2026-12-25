"""Unit tests for ROI cropping and change detection."""

import numpy as np

from hardsub_extractor.models import ROIRect
from hardsub_extractor.preprocessing import (
    compute_diff_signature,
    crop_roi,
    is_likely_blank,
    measure_change,
    resize_for_ocr,
)


def test_roi_crop_and_change_detection():
    frame1 = np.zeros((360, 640, 3), dtype=np.uint8)
    roi = ROIRect(x=0.1, y=0.75, w=0.8, h=0.2)
    crop1 = crop_roi(frame1, roi)
    assert crop1.shape[0] == 72
    assert crop1.shape[1] == 512

    sig1 = compute_diff_signature(crop1)
    assert is_likely_blank(sig1)

    frame2 = frame1.copy()
    # Draw outlined subtitle-like white bars (matches white-with-dark-outline detector)
    frame2[286:324, 116:524] = 0
    frame2[290:320, 120:520] = 255
    crop2 = crop_roi(frame2, roi)
    sig2 = compute_diff_signature(crop2)
    assert not is_likely_blank(sig2)
    assert measure_change(sig1, sig2) > 5.0
    assert measure_change(sig2, sig2) == 0.0

    tall = np.zeros((300, 900, 3), dtype=np.uint8)
    small = resize_for_ocr(tall, target_height=120)
    assert small.shape[0] == 120
