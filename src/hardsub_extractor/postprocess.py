"""Temporal deduplication, merging, and confidence/noise flagging."""

from __future__ import annotations

import re
from collections.abc import Iterable

from rapidfuzz import fuzz

from .models import ExtractionConfig, RawDetection, ReviewStatus, SubtitleSegment

# Characters considered pure punctuation / noise when standing alone
_PURE_NOISE_RE = re.compile(r"^[\s\W_]+$", re.UNICODE)
_HAS_CJK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]", re.UNICODE)
_HAS_ALNUM_RE = re.compile(r"[A-Za-z0-9]", re.UNICODE)


def is_hallucinated_non_cjk(text: str) -> bool:
    """Reject isolated non-Chinese artifacts (e.g. a person's feet read as 'M', 'I', 'l').

    Since target videos are Chinese (Simplified/Traditional) with occasional numbers
    and punctuation, short 1-3 char pure-Latin/symbol detections with zero CJK characters
    are almost always visual hallucinations from background shapes.
    """
    cleaned = re.sub(r"\s+", "", text).strip()
    if not cleaned:
        return True
    if _PURE_NOISE_RE.match(cleaned):
        return True
    if _HAS_CJK_RE.search(cleaned):
        return False
    # Zero Chinese characters: reject short Latin/symbol hallucinations like "M", "Il", "H."
    if len(cleaned) <= 3:
        return True
    # Pure digits/symbols shorter than 2 chars are also ignored
    if not _HAS_ALNUM_RE.search(cleaned):
        return True
    return False


def normalize_text(text: str) -> str:
    """Normalize whitespace and line breaks while preserving Chinese/English text."""
    lines = [re.sub(r"\s+", " ", line).strip() for line in text.splitlines()]
    lines = [ln for ln in lines if ln]
    return "\n".join(lines)


def _compare_key(text: str) -> str:
    """Compact string used for fuzzy comparison across frames."""
    return re.sub(r"\s+", "", text).lower()


def is_noisy_text(text: str) -> bool:
    """Return True if OCR text looks like background artifacts or garbled symbols."""
    cleaned = text.strip()
    if not cleaned:
        return True
    if _PURE_NOISE_RE.match(cleaned):
        return True
    if not (_HAS_CJK_RE.search(cleaned) or _HAS_ALNUM_RE.search(cleaned)):
        return True
    return False


def evaluate_segment_flags(
    text: str,
    confidence: float,
    duration_ms: int,
    config: ExtractionConfig,
    extra_reasons: Iterable[str] = (),
) -> list[str]:
    """Determine why a segment should be flagged for manual user approval."""
    reasons = list(extra_reasons)
    if confidence < config.confidence_threshold:
        reasons.append(f"Low confidence ({confidence:.2f} < {config.confidence_threshold:.2f})")
    if is_noisy_text(text):
        reasons.append("Suspicious / noisy text")
    if duration_ms < config.min_duration_ms:
        reasons.append(f"Short duration ({duration_ms}ms)")
    # Deduplicate while preserving order
    return list(dict.fromkeys(reasons))


def _pick_best_text(candidates: list[tuple[str, float]]) -> str:
    """Choose the highest-confidence non-empty text (preferring slightly richer read on tie)."""
    if not candidates:
        return ""
    return max(candidates, key=lambda item: (round(item[1], 3), len(item[0])))[0]


def merge_detections(
    detections: list[RawDetection],
    config: ExtractionConfig,
    *,
    last_frame_ms: int | None = None,
) -> list[SubtitleSegment]:
    """Merge consecutive RawDetections into timestamped SubtitleSegments."""
    if not detections:
        return []

    sample_step_ms = int(round(1000.0 / max(0.25, config.sample_fps)))
    segments: list[SubtitleSegment] = []

    active_start = 0
    active_last_ts = 0
    active_explicit_end: int | None = None
    active_candidates: list[tuple[str, float]] = []
    active_conf_sum = 0.0
    active_thumb: str | None = None
    active_extra_reasons: list[str] = []
    active_count = 0

    def flush(next_start_ms: int | None) -> None:
        nonlocal active_candidates, active_conf_sum, active_thumb, active_extra_reasons, active_count
        nonlocal active_explicit_end
        if not active_candidates:
            return
        text = _pick_best_text(active_candidates)
        avg_conf = active_conf_sum / max(1, active_count)
        if next_start_ms is not None:
            end_ms = next_start_ms
        elif active_explicit_end is not None:
            end_ms = active_explicit_end
        else:
            end_ms = active_last_ts + sample_step_ms
        if last_frame_ms is not None and end_ms > last_frame_ms:
            end_ms = max(active_start + 50, last_frame_ms)
        if end_ms <= active_start:
            end_ms = active_start + max(50, sample_step_ms)

        reasons = evaluate_segment_flags(
            text=text,
            confidence=avg_conf,
            duration_ms=end_ms - active_start,
            config=config,
            extra_reasons=active_extra_reasons,
        )
        status = ReviewStatus.NEEDS_REVIEW if reasons else ReviewStatus.APPROVED
        segments.append(
            SubtitleSegment(
                index=len(segments) + 1,
                start_ms=active_start,
                end_ms=end_ms,
                text=text,
                confidence=round(avg_conf, 4),
                status=status,
                reasons=reasons,
                thumbnail_path=active_thumb,
                ocr_count=active_count,
            )
        )
        active_candidates = []
        active_conf_sum = 0.0
        active_thumb = None
        active_extra_reasons = []
        active_count = 0
        active_explicit_end = None

    for det in detections:
        text = normalize_text(det.text)
        if not text:
            # Blank frame cleanly closes any active subtitle segment
            if active_candidates:
                flush(next_start_ms=det.timestamp_ms)
            continue

        if not active_candidates:
            active_start = det.timestamp_ms
            active_last_ts = det.timestamp_ms
            active_explicit_end = det.end_timestamp_ms
            active_candidates = [(text, det.confidence)]
            active_conf_sum = det.confidence
            active_thumb = det.thumbnail_path
            active_extra_reasons = []
            active_count = 1
            continue

        curr_key = _compare_key(text)
        ref_key = _compare_key(_pick_best_text(active_candidates))
        sim = fuzz.ratio(ref_key, curr_key)

        if sim >= config.similarity_threshold:
            active_last_ts = det.timestamp_ms
            if det.end_timestamp_ms is not None:
                active_explicit_end = det.end_timestamp_ms
            active_candidates.append((text, det.confidence))
            active_conf_sum += det.confidence
            active_count += 1
            if active_thumb is None and det.thumbnail_path is not None:
                active_thumb = det.thumbnail_path
        else:
            # Ambiguous transition? Flag both adjacent segments if similarity is borderline.
            ambiguous = config.ambiguous_similarity_low <= sim < config.similarity_threshold
            if ambiguous:
                active_extra_reasons.append(f"Borderline change ({sim:.0f}% match with next)")
            flush(next_start_ms=det.timestamp_ms)
            active_start = det.timestamp_ms
            active_last_ts = det.timestamp_ms
            active_explicit_end = det.end_timestamp_ms
            active_candidates = [(text, det.confidence)]
            active_conf_sum = det.confidence
            active_thumb = det.thumbnail_path
            active_extra_reasons = (
                [f"Borderline change ({sim:.0f}% match with prev)"] if ambiguous else []
            )
            active_count = 1

    if active_candidates:
        flush(next_start_ms=None)

    return segments
