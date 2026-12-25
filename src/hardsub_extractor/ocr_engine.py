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


class RapidOCREngine:
    """Lazy-loading RapidOCR engine with optional OpenCC Simplified/Traditional conversion."""

    def __init__(
        self,
        *,
        script_mode: ScriptMode = ScriptMode.AUTO,
        custom_rec_model_path: str = "",
        custom_rec_keys_path: str = "",
    ) -> None:
        self.script_mode = script_mode
        self.custom_rec_model_path = custom_rec_model_path.strip()
        self.custom_rec_keys_path = custom_rec_keys_path.strip()
        self._engine: Any = None
        self._converter: Any = None

    def _ensure_loaded(self) -> None:
        if self._engine is None:
            from rapidocr_onnxruntime import RapidOCR

            kwargs: dict[str, Any] = {}
            if self.custom_rec_model_path:
                kwargs["rec_model_path"] = self.custom_rec_model_path
            if self.custom_rec_keys_path:
                kwargs["rec_keys_path"] = self.custom_rec_keys_path
            # Keep angle classifier disabled for horizontal subtitles to save CPU time
            kwargs["use_angle_cls"] = False
            self._engine = RapidOCR(**kwargs)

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
