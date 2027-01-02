"""Gaussian Blur mask effect plugin for HardSub Extractor Stage 4."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from hardsub_extractor.effect_plugins import EffectControlSpec

EFFECT_ID = "gaussian_blur"
EFFECT_NAME = "Gaussian Blur"
EFFECT_CATEGORY = "Video Effects -> Blur"

EFFECT_CONTROLS = [
    EffectControlSpec(
        key="enabled",
        label="Mask Active",
        kind="checkbox",
        default=True,
    ),
    EffectControlSpec(
        key="blur_sigma",
        label="Blurriness",
        kind="slider",
        default=12.0,
        minimum=0,
        maximum=40,
        step=1,
    ),
    EffectControlSpec(
        key="feather",
        label="Mask Feather",
        kind="slider",
        default=4,
        minimum=0,
        maximum=30,
        step=1,
    ),
    EffectControlSpec(
        key="opacity",
        label="Mask Opacity",
        kind="slider",
        default=0.95,
        minimum=10,
        maximum=100,
        step=1,
        scale=0.01,
    ),
    EffectControlSpec(
        key="time_range",
        label="Limit to Time Range (ms)",
        kind="timerange",
        default=None,
        minimum=0,
        maximum=36000000,
        step=500,
    ),
]


GLSL_FRAGMENT = """#version 330 core
in vec2 v_uv;
out vec4 fragColor;
uniform sampler2D u_tex;
uniform vec2 u_texel;
uniform vec4 u_rect;
uniform float u_param0;

void main() {
    vec2 rmin = u_rect.xy;
    vec2 rmax = u_rect.xy + u_rect.zw;
    float step_px = max(0.75, max(0.5, u_param0) * 0.28);
    vec4 acc = vec4(0.0);
    float wsum = 0.0;
    for (int dy = -2; dy <= 2; ++dy) {
        for (int dx = -2; dx <= 2; ++dx) {
            float w = exp(-0.22 * float(dx * dx + dy * dy));
            vec2 suv = clamp(v_uv + vec2(float(dx), float(dy)) * step_px * u_texel, rmin, rmax);
            acc += texture(u_tex, suv) * w;
            wsum += w;
        }
    }
    fragColor = acc / max(1e-5, wsum);
}
"""


def apply_preview_roi(roi_bgr: np.ndarray, mask: Any) -> np.ndarray:
    """CPU fallback Gaussian Blur when OpenGL GLSL preview is unavailable."""
    sigma = max(0.5, float(getattr(mask, "blur_sigma", 12.0)))
    ksize = int(round(sigma * 2.5)) * 2 + 1
    ksize = max(3, min(45, ksize))
    return cv2.GaussianBlur(roi_bgr, (ksize, ksize), sigmaX=sigma, sigmaY=sigma)


def build_ffmpeg_filter(mask: Any) -> str:
    """Return the FFmpeg `gblur` filter expression for final MP4 export."""
    sigma = max(0.5, float(getattr(mask, "blur_sigma", 12.0)))
    return f"gblur=sigma={sigma:.2f}"
