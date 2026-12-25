"""Tests for anti-hallucination filter (prevents feet/background read as 'M')."""

import numpy as np

from hardsub_extractor.postprocess import is_hallucinated_non_cjk
from hardsub_extractor.preprocessing import (
    build_subtitle_mask,
    has_subtitle_like_content,
    measure_mask_change,
)


def test_rejects_isolated_latin_hallucinations():
    # Feet/shapes misread as random single/short Latin chars or punctuation
    assert is_hallucinated_non_cjk("M") is True
    assert is_hallucinated_non_cjk(" I ") is True
    assert is_hallucinated_non_cjk("ll") is True
    assert is_hallucinated_non_cjk("H.") is True
    assert is_hallucinated_non_cjk("---") is True
    # Valid Chinese (Simplified & Traditional) subtitles MUST pass
    assert is_hallucinated_non_cjk("你") is False
    assert is_hallucinated_non_cjk("你好世界") is False
    assert is_hallucinated_non_cjk("歡迎光臨") is False
    assert is_hallucinated_non_cjk("第12集") is False


def test_subtitle_mask_ignores_moving_background_and_detects_outlined_text():
    # Background changes brightly without dark outline (e.g. sky / bright floor / moving leg)
    bg1 = np.full((100, 480, 3), 120, dtype=np.uint8)
    bg2 = bg1.copy()
    bg2[10:90, 200:260] = 200  # Bright moving region with NO dark outline
    m1 = build_subtitle_mask(bg1)
    m2 = build_subtitle_mask(bg2)
    assert not has_subtitle_like_content(m1)
    assert measure_mask_change(m1, m2) == 0.0

    # Outlined white subtitle strokes over dark outline ARE detected
    sub = bg1.copy()
    for x in range(80, 380, 24):
        sub[40:70, x : x + 14] = (0, 0, 0)  # Dark outline
        sub[44:66, x + 3 : x + 11] = (255, 255, 255)  # White glyph stroke
    m_sub = build_subtitle_mask(sub)
    assert has_subtitle_like_content(m_sub)
    assert measure_mask_change(m1, m_sub) > 80.0
