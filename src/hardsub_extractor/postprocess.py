"""Temporal deduplication, fuzzy merging, voting, two-tier filtering, and typo cleanup."""

from __future__ import annotations

import dataclasses
import json
import re
import sys
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path

from rapidfuzz import fuzz

from .models import ExtractionConfig, RawDetection, ReviewStatus, SubtitleSegment

# Characters considered pure punctuation / noise when standing alone
_PURE_NOISE_RE = re.compile(r"^[\s\W_]+$", re.UNICODE)
_HAS_CJK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]", re.UNICODE)
_HAS_ALNUM_RE = re.compile(r"[A-Za-z0-9]", re.UNICODE)
_WATERMARK_PHRASES = (
    "版权视频",
    "权视频",
    "禁止商用",
    "禁止搬运",
    "严禁搬运",
    "盗版必究",
    "未经允许",
    "原创画过儿",
    "原创回过儿",
    "回过儿不凡",
)
_WATERMARK_RE = re.compile(
    "(?:" + "|".join(re.escape(p) for p in _WATERMARK_PHRASES) + r")[，,。.\s]*"
)
_LEADING_ORPHAN_ASCII_RE = re.compile(r"^[A-Za-z]\s+(?=[\u4e00-\u9fff\u3400-\u4dbf])")


def is_watermark_text(text: str) -> bool:
    """Return True if an OCR box is a boilerplate copyright/watermark overlay."""
    compact = re.sub(r"[\s，,。.]", "", text)
    if not compact:
        return False
    return any(p in compact for p in _WATERMARK_PHRASES)


def strip_inline_watermarks(text: str) -> str:
    """Remove known copyright watermark phrases and orphan single-letter prefixes."""
    cleaned_lines: list[str] = []
    for raw_line in text.splitlines():
        line = _WATERMARK_RE.sub("", raw_line).strip()
        # Strip partial fragments left by watermark OCR (e.g. '止商用 ', '票止间 ').
        line = re.sub(r"^(?:止商用|顾权视频[，,]?|票止间)\s*", "", line).strip()
        line = _LEADING_ORPHAN_ASCII_RE.sub("", line).strip()
        if line:
            cleaned_lines.append(line)
    return "\n".join(cleaned_lines)
_STRIP_COMPARE_PUNCT_RE = re.compile(
    r"[\s\.,;:!?'" r'"()\[\]{}\-_~`|\\/。，、；：！？…·「」『』《》〈〉【】（）—～]+',
    re.UNICODE,
)
_ELLIPSIS_RE = re.compile(r"(?:\.{2,}|…\.+|\.+…+|……+)")
_TRAILING_CJK_DOT_RE = re.compile(r"([\u4e00-\u9fff\u3400-\u4dbf])\.$")

# Cached typo map: (path_str, mtime_ns) -> dict[str, str]
_TYPO_MAP_CACHE: tuple[str, int, dict[str, str]] | None = None


def get_typo_map_path() -> Path | None:
    """Locate editable `configs/typo_map.json` (supports frozen exe and source tree)."""
    candidates: list[Path] = []
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        candidates.append(exe_dir / "configs" / "typo_map.json")
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            candidates.append(Path(meipass) / "configs" / "typo_map.json")
    repo_root = Path(__file__).resolve().parents[2]
    candidates.extend(
        [
            repo_root / "configs" / "typo_map.json",
            Path.cwd() / "configs" / "typo_map.json",
        ]
    )
    for c in candidates:
        if c.exists() and c.is_file():
            return c
    return None


def load_typo_map(path: Path | None = None) -> dict[str, str]:
    """Load user-editable OCR typo replacement map, cached by file mtime."""
    global _TYPO_MAP_CACHE
    target = path or get_typo_map_path()
    if target is None or not target.exists():
        return {}
    try:
        mtime_ns = target.stat().st_mtime_ns
        key = str(target.resolve())
        if _TYPO_MAP_CACHE is not None and _TYPO_MAP_CACHE[0] == key and _TYPO_MAP_CACHE[1] == mtime_ns:
            return _TYPO_MAP_CACHE[2]
        raw = json.loads(target.read_text(encoding="utf-8"))
        data = (
            {str(k): str(v) for k, v in raw.items() if str(k)}
            if isinstance(raw, dict)
            else {}
        )
        _TYPO_MAP_CACHE = (key, mtime_ns, data)
        return data
    except Exception:
        return {}


def apply_typo_map(text: str, typo_map: dict[str, str] | None = None) -> str:
    """Apply deterministic OCR typo substitutions in a single longest-first pass."""
    mapping = load_typo_map() if typo_map is None else typo_map
    if not mapping or not text:
        return text
    keys = sorted((k for k in mapping if k), key=len, reverse=True)
    if not keys:
        return text
    pattern = re.compile("|".join(re.escape(k) for k in keys))
    return pattern.sub(lambda m: mapping[m.group(0)], text)


def is_hallucinated_non_cjk(text: str) -> bool:
    """Reject isolated non-Chinese artifacts (e.g. a person's feet read as 'M', 'I', 'l')."""
    cleaned = re.sub(r"\s+", "", text).strip()
    if not cleaned:
        return True
    if _PURE_NOISE_RE.match(cleaned):
        return True
    if _HAS_CJK_RE.search(cleaned):
        return False
    if len(cleaned) <= 3:
        return True
    if not _HAS_ALNUM_RE.search(cleaned):
        return True
    return False


def clean_subtitle_text(text: str, *, apply_typos: bool = True) -> str:
    """Deterministic OCR punctuation & typo cleanup tuned for Chinese & mixed subtitles."""
    out_lines: list[str] = []
    for raw_line in text.splitlines():
        line = re.sub(r"\s+", " ", raw_line).strip()
        if not line:
            continue
        line = _ELLIPSIS_RE.sub("…", line)
        line = line.replace("。.", "。").replace(".。", "。")
        line = re.sub(r"。{2,}", "。", line)
        line = re.sub(r"，{2,}", "，", line)
        line = re.sub(r"！{2,}", "！", line)
        line = re.sub(r"？{2,}", "？", line)
        line = _TRAILING_CJK_DOT_RE.sub(r"\1", line)
        if apply_typos:
            line = strip_inline_watermarks(line)
            line = apply_typo_map(line)
        line = line.strip()
        if line:
            out_lines.append(line)
    return "\n".join(out_lines)


def normalize_text(text: str) -> str:
    """Normalize whitespace, line breaks, and Chinese/mixed OCR punctuation."""
    return clean_subtitle_text(text)


def _compare_key(text: str) -> str:
    """Punctuation- and whitespace-insensitive key for fuzzy comparison across frames."""
    return _STRIP_COMPARE_PUNCT_RE.sub("", text).lower()


def _effective_similarity_threshold(
    ref_key: str,
    curr_key: str,
    config: ExtractionConfig,
) -> float:
    """Use 84% for short lines (<6 chars) and 80% for longer lines (>=6 chars)."""
    if min(len(ref_key), len(curr_key)) >= 6:
        return min(config.similarity_threshold, config.similarity_threshold_long)
    return config.similarity_threshold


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
    return list(dict.fromkeys(reasons))


def _pick_best_text(candidates: list[tuple[str, float]]) -> str:
    """Multi-frame majority voting weighted by OCR confidence.

    Aggregates confidence scores across identical readings so two consistent frames
    beat a single glitched/faded frame with slightly higher individual score.
    """
    if not candidates:
        return ""
    scores: dict[str, float] = defaultdict(float)
    counts: dict[str, int] = defaultdict(int)
    for text, conf in candidates:
        if not text:
            continue
        scores[text] += max(0.0, float(conf))
        counts[text] += 1
    if not scores:
        return ""
    return max(
        scores.keys(),
        key=lambda t: (round(scores[t], 3), counts[t], len(t)),
    )


def _is_touching_single_char_glitch(
    key_a: str,
    conf_a: float,
    dur_a: int,
    key_b: str,
    conf_b: float,
    dur_b: int,
    conf_threshold: float,
    min_duration_ms: int,
) -> bool:
    """Detect when touching segments are 1-char OCR variants of the same subtitle.

    Matches:
    - A low-confidence 2..6 char misread touching a confident sibling (e.g. '福狂' 0.58 -> '猖狂' 0.89).
    - A short micro-split (< min_duration_ms, e.g. 100ms) on >=3 char lines differing by 1 char
      in the same slot due to a flashy background (e.g. '好端端的' 100ms -> '好瑞端的' 500ms).
    """
    if not key_a or not key_b or len(key_a) != len(key_b) or len(key_a) < 2 or len(key_a) > 6:
        return False
    same_pos = sum(1 for ca, cb in zip(key_a, key_b, strict=True) if ca == cb)
    min_match = 1 if len(key_a) == 2 else len(key_a) - 1
    if same_pos < min_match:
        return False

    low_c = min(conf_a, conf_b)
    high_c = max(conf_a, conf_b)
    if low_c < conf_threshold and high_c >= conf_threshold:
        return True
    return len(key_a) >= 3 and min(dur_a, dur_b) < min_duration_ms


def coalesce_segments(
    segments: list[SubtitleSegment],
    config: ExtractionConfig,
) -> list[SubtitleSegment]:
    """Merge adjacent/near-adjacent fuzzy-matching segments (bridges brief blank glitches)."""
    if len(segments) <= 1:
        return segments

    merged: list[SubtitleSegment] = []
    for seg in segments:
        if not merged:
            merged.append(seg)
            continue
        prev = merged[-1]
        gap = seg.start_ms - prev.end_ms
        key_a = _compare_key(prev.text)
        key_b = _compare_key(seg.text)
        if gap <= config.merge_gap_ms and key_a and key_b:
            thr = _effective_similarity_threshold(key_a, key_b, config)
            sim = fuzz.ratio(key_a, key_b)
            shorter = min(len(key_a), len(key_b))
            longer = max(len(key_a), len(key_b))
            # Avoid collapsing distinct short/long lines like '对' -> '对不起'.
            is_sub = (
                gap <= 300
                and shorter >= 2
                and (shorter / float(longer)) >= 0.65
                and (key_a in key_b or key_b in key_a)
            )
            is_glitch = gap <= 150 and _is_touching_single_char_glitch(
                key_a,
                prev.confidence,
                prev.duration_ms,
                key_b,
                seg.confidence,
                seg.duration_ms,
                config.confidence_threshold,
                config.min_duration_ms,
            )
            if sim >= thr or is_sub or is_glitch:
                keep_new = (
                    (len(key_b) > len(key_a) and seg.confidence >= prev.confidence - 0.08)
                    or (len(key_b) == len(key_a) and seg.confidence > prev.confidence)
                )
                prev.text = clean_subtitle_text(seg.text if keep_new else prev.text)
                total_w = max(1, prev.ocr_count + seg.ocr_count)
                if is_glitch and sim < thr:
                    # Do not let a low-confidence flashed frame drag down the clean reading.
                    weighted_conf = max(prev.confidence, seg.confidence)
                else:
                    weighted_conf = (
                        prev.confidence * max(1, prev.ocr_count)
                        + seg.confidence * max(1, seg.ocr_count)
                    ) / float(total_w)
                prev.end_ms = max(prev.end_ms, seg.end_ms)
                prev.confidence = round(weighted_conf, 4)
                prev.ocr_count = total_w
                if prev.thumbnail_path is None:
                    prev.thumbnail_path = seg.thumbnail_path
                combined_extra = [
                    r
                    for r in (*prev.reasons, *seg.reasons)
                    if "Low confidence" not in r
                    and "Short duration" not in r
                    and "Borderline change" not in r
                ]
                prev.reasons = evaluate_segment_flags(
                    text=prev.text,
                    confidence=prev.confidence,
                    duration_ms=prev.end_ms - prev.start_ms,
                    config=config,
                    extra_reasons=combined_extra,
                )
                prev.status = ReviewStatus.NEEDS_REVIEW if prev.reasons else ReviewStatus.APPROVED
                continue
        merged.append(seg)

    for idx, s in enumerate(merged, start=1):
        s.index = idx
    return merged


def merge_detections(
    detections: list[RawDetection],
    config: ExtractionConfig,
    *,
    last_frame_ms: int | None = None,
) -> list[SubtitleSegment]:
    """Merge consecutive RawDetections into timestamped SubtitleSegments.

    Applies two-tier confidence filtering:
    - Hard-drop non-empty junk below `config.hard_drop_confidence` (default 0.40).
    - Flag middle band `[hard_drop_confidence, confidence_threshold)` as `NEEDS_REVIEW`.
    """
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
        text = clean_subtitle_text(_pick_best_text(active_candidates))
        avg_conf = active_conf_sum / max(1, active_count)
        if next_start_ms is not None:
            if (
                active_explicit_end is not None
                and active_explicit_end > active_start
                and next_start_ms - active_explicit_end > sample_step_ms
            ):
                # Do not stretch previous line across missed blanks/hard-drops.
                end_ms = active_explicit_end
            else:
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
            if active_candidates:
                flush(next_start_ms=det.timestamp_ms)
            continue

        # Tier 1: hard-drop very low confidence junk (< 0.40 by default) and close active
        # line if the junk occurs well past the active subtitle's end.
        if det.confidence < config.hard_drop_confidence:
            if (
                active_candidates
                and det.timestamp_ms - (active_explicit_end or active_last_ts) > sample_step_ms
            ):
                flush(next_start_ms=active_explicit_end or (active_last_ts + sample_step_ms))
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
        sim = fuzz.ratio(ref_key, curr_key) if (ref_key and curr_key) else 0.0
        eff_thr = _effective_similarity_threshold(ref_key, curr_key, config)

        if sim >= eff_thr:
            active_last_ts = det.timestamp_ms
            if det.end_timestamp_ms is not None:
                active_explicit_end = det.end_timestamp_ms
            active_candidates.append((text, det.confidence))
            active_conf_sum += det.confidence
            active_count += 1
            if active_thumb is None and det.thumbnail_path is not None:
                active_thumb = det.thumbnail_path
        else:
            ambiguous = config.ambiguous_similarity_low <= sim < eff_thr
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

    return coalesce_segments(segments, config)


def merge_two_segments(
    segments: list[SubtitleSegment],
    source_idx: int,
    target_idx: int,
    *,
    min_duration_ms: int = 350,
    confidence_threshold: float = 0.80,
) -> tuple[list[SubtitleSegment], int]:
    """Manually merge `source_idx` onto `target_idx` (drag-and-drop duplicate merge).

    Keeps the target segment's text (falling back to source if target text is empty),
    expands timestamps to span both segments, removes `source_idx`, sorts
    chronologically, re-numbers 1..N, and returns `(updated_segments, merged_idx)`.
    """
    n = len(segments)
    if source_idx == target_idx:
        raise ValueError("source_idx and target_idx must differ")
    if not (0 <= source_idx < n) or not (0 <= target_idx < n):
        raise IndexError(f"Segment index out of range: source={source_idx}, target={target_idx}, len={n}")

    src = segments[source_idx]
    dst = segments[target_idx]

    start_ms = min(dst.start_ms, src.start_ms)
    end_ms = max(dst.end_ms, src.end_ms)
    duration_ms = max(0, end_ms - start_ms)

    kept_text = dst.text.strip() or src.text.strip()
    kept_translation = dst.translated_text.strip() or src.translated_text.strip()
    merged_conf = round(max(dst.confidence, src.confidence), 4)
    merged_count = max(1, dst.ocr_count) + max(1, src.ocr_count)
    thumb = dst.thumbnail_path or src.thumbnail_path

    if dst.status == ReviewStatus.APPROVED:
        merged_reasons: list[str] = []
        merged_status = ReviewStatus.APPROVED
    else:
        merged_reasons = [
            r
            for r in dst.reasons
            if "Borderline change" not in r
            and not (duration_ms >= min_duration_ms and "Short duration" in r)
            and not (merged_conf >= confidence_threshold and "Low confidence" in r)
        ]
        merged_status = (
            ReviewStatus.NEEDS_REVIEW if merged_reasons else ReviewStatus.APPROVED
        )

    merged_seg = dataclasses.replace(
        dst,
        start_ms=start_ms,
        end_ms=end_ms,
        text=kept_text,
        confidence=merged_conf,
        status=merged_status,
        reasons=merged_reasons,
        thumbnail_path=thumb,
        ocr_count=merged_count,
        translated_text=kept_translation,
    )

    updated: list[SubtitleSegment] = []
    for idx, seg in enumerate(segments):
        if idx == source_idx:
            continue
        if idx == target_idx:
            updated.append(merged_seg)
        else:
            updated.append(dataclasses.replace(seg, reasons=list(seg.reasons)))

    updated.sort(key=lambda s: (s.start_ms, s.end_ms))
    merged_idx = -1
    for i, seg in enumerate(updated):
        seg.index = i + 1
        if seg is merged_seg:
            merged_idx = i
    return updated, merged_idx
