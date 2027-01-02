"""Core data models for HardSub Extractor."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from enum import StrEnum
from typing import Any, Literal

OptimizeProfile = Literal["eco", "balanced", "turbo"]
AccuracyMode = Literal["fast", "balanced", "accurate"]
ExtractionStage = Literal["", "verify", "refine"]

_VALID_OPTIMIZE_PROFILES: tuple[OptimizeProfile, ...] = ("eco", "balanced", "turbo")
_VALID_ACCURACY_MODES: tuple[AccuracyMode, ...] = ("fast", "balanced", "accurate")


class ReviewStatus(StrEnum):
    """Verification state of an extracted subtitle segment."""

    VERIFIED = "verified"
    NEEDS_REVIEW = "needs_review"
    APPROVED = "approved"
    IGNORED = "ignored"


class ScriptMode(StrEnum):
    """Chinese script handling mode after OCR."""

    AUTO = "auto"  # Keep RapidOCR output as-is
    SIMPLIFIED = "simplified"  # Convert Traditional -> Simplified (OpenCC t2s)
    TRADITIONAL = "traditional"  # Convert Simplified -> Traditional (OpenCC s2t)


class TranslationProvider(StrEnum):
    """Supported cloud AI model APIs for subtitle translation."""

    GEMINI = "gemini"
    OPENAI = "openai"
    DEEPSEEK = "deepseek"
    OPENROUTER = "openrouter"


class SrtExportMode(StrEnum):
    """SRT text formatting mode."""

    ORIGINAL = "original"
    TRANSLATED = "translated"
    BILINGUAL = "bilingual"  # Chinese on top + translated line below


class ApiErrorKind(StrEnum):
    """Structured classification for translation API errors."""

    OK = "ok"
    EMPTY_KEY = "empty_key"
    UNAUTHORIZED = "unauthorized"
    FORBIDDEN = "forbidden"
    MODEL_NOT_FOUND = "model_not_found"
    RATE_LIMITED = "rate_limited"
    QUOTA_EXHAUSTED = "quota_exhausted"
    OFFLINE_NETWORK = "offline_network"
    TIMEOUT = "timeout"
    HTTP_ERROR = "http_error"
    PARSE_ERROR = "parse_error"


@dataclass
class ROIRect:
    """Normalized region of interest (0.0 .. 1.0) relative to video frame dimensions.

    Storing normalized coordinates keeps the ROI accurate even if the preview canvas
    is resized or the video resolution changes.
    """

    x: float = 0.08
    y: float = 0.78
    w: float = 0.84
    h: float = 0.16

    def clamped(self) -> ROIRect:
        x = max(0.0, min(1.0, self.x))
        y = max(0.0, min(1.0, self.y))
        w = max(0.02, min(1.0 - x, self.w))
        h = max(0.02, min(1.0 - y, self.h))
        return ROIRect(x=x, y=y, w=w, h=h)

    def to_pixels(self, frame_w: int, frame_h: int) -> tuple[int, int, int, int]:
        """Return (x1, y1, x2, y2) clamped pixel bounds."""
        r = self.clamped()
        x1 = int(round(r.x * frame_w))
        y1 = int(round(r.y * frame_h))
        x2 = int(round((r.x + r.w) * frame_w))
        y2 = int(round((r.y + r.h) * frame_h))
        x1 = max(0, min(frame_w - 2, x1))
        y1 = max(0, min(frame_h - 2, y1))
        x2 = max(x1 + 2, min(frame_w, x2))
        y2 = max(y1 + 2, min(frame_h, y2))
        return x1, y1, x2, y2

    def to_dict(self) -> dict[str, float]:
        return asdict(self.clamped())

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ROIRect:
        return cls(
            x=float(data.get("x", 0.08)),
            y=float(data.get("y", 0.78)),
            w=float(data.get("w", 0.84)),
            h=float(data.get("h", 0.16)),
        ).clamped()


@dataclass
class ExtractionConfig:
    """User-configurable extraction parameters tuned for low-end CPUs."""

    sample_fps: float = 2.0
    change_threshold: float = 3.5  # Mean abs grayscale diff (0-255) to trigger OCR
    similarity_threshold: float = 84.0  # RapidFuzz ratio (0-100) for short lines (< 6 chars)
    similarity_threshold_long: float = 80.0  # RapidFuzz ratio (0-100) for longer lines (>= 6 chars)
    merge_gap_ms: int = 600  # Bridge brief blank/glitched gaps when adjacent text matches
    ambiguous_similarity_low: float = 60.0  # Flag merge ambiguity in [low, similarity_threshold)
    confidence_threshold: float = 0.80  # >= 0.80 -> auto APPROVED; [hard_drop, 0.80) -> NEEDS_REVIEW
    hard_drop_confidence: float = 0.40  # < 0.40 -> hard-dropped as junk (two-tier filter)
    min_duration_ms: int = 350  # Shorter segments -> NEEDS_REVIEW
    target_roi_height: int = 128  # Downscale huge ROIs to speed up CPU OCR (0 = disable)
    enhance_contrast: bool = False  # Optional CLAHE + sharpening for faint/outlined subs
    binarize: bool = False  # Optional adaptive threshold for stylized subs
    script_mode: ScriptMode = ScriptMode.AUTO
    custom_rec_model_path: str = ""  # Optional path to custom ONNX rec model (e.g. cht)
    custom_rec_keys_path: str = ""  # Optional path to custom dict keys txt
    start_sec: float = 0.0
    end_sec: float | None = None  # None = until end of video
    roi: ROIRect = field(default_factory=ROIRect)
    save_thumbnails: bool = True  # Save small JPEG crops only for flagged rows
    refine_timestamps: bool = True  # Binary-search exact ±1-frame boundaries (0 extra OCR)
    enhance_decoding: bool = False  # GPU hwaccel video decode + GPU OCR provider when available
    optimize_mode: bool = False  # Hybrid smart chunking + faster decode/refine tuning
    optimize_profile: OptimizeProfile = "balanced"
    accuracy_mode: AccuracyMode = "balanced"
    max_ram_mb: int = 2048  # Native engine RAM governor budget (capped at 50% physical RAM)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["script_mode"] = self.script_mode.value
        d["roi"] = self.roi.to_dict()
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ExtractionConfig:
        valid_names = {f.name for f in fields(cls)}
        raw = {k: v for k, v in data.items() if k in valid_names}
        if "roi" in raw and isinstance(raw["roi"], dict):
            raw["roi"] = ROIRect.from_dict(raw["roi"])
        if "script_mode" in raw and isinstance(raw["script_mode"], str):
            try:
                raw["script_mode"] = ScriptMode(raw["script_mode"])
            except ValueError:
                raw["script_mode"] = ScriptMode.AUTO
        if raw.get("optimize_profile") not in _VALID_OPTIMIZE_PROFILES:
            raw["optimize_profile"] = "balanced"
        if raw.get("accuracy_mode") not in _VALID_ACCURACY_MODES:
            raw["accuracy_mode"] = "balanced"
        if "max_ram_mb" in raw:
            try:
                raw["max_ram_mb"] = max(512, int(raw["max_ram_mb"]))
            except (TypeError, ValueError):
                raw["max_ram_mb"] = 2048
        return cls(**raw)


@dataclass
class RawDetection:
    """Single OCR detection sampled at a video timestamp."""

    timestamp_ms: int
    text: str
    confidence: float
    thumbnail_path: str | None = None
    end_timestamp_ms: int | None = None


@dataclass
class SubtitleSegment:
    """Merged subtitle event ready for review and export."""

    index: int
    start_ms: int
    end_ms: int
    text: str
    confidence: float
    status: ReviewStatus = ReviewStatus.VERIFIED
    reasons: list[str] = field(default_factory=list)
    thumbnail_path: str | None = None
    ocr_count: int = 1
    translated_text: str = ""

    @property
    def duration_ms(self) -> int:
        return max(0, self.end_ms - self.start_ms)

    @property
    def needs_review(self) -> bool:
        return self.status == ReviewStatus.NEEDS_REVIEW

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["status"] = self.status.value
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SubtitleSegment:
        return cls(
            index=int(data["index"]),
            start_ms=int(data["start_ms"]),
            end_ms=int(data["end_ms"]),
            text=str(data["text"]),
            confidence=float(data.get("confidence", 1.0)),
            status=ReviewStatus(data.get("status", ReviewStatus.VERIFIED.value)),
            reasons=list(data.get("reasons", [])),
            thumbnail_path=data.get("thumbnail_path"),
            ocr_count=int(data.get("ocr_count", 1)),
            translated_text=str(data.get("translated_text") or ""),
        )


@dataclass
class ExtractionStats:
    """Live telemetry for UI progress display."""

    total_duration_ms: int = 0
    current_ms: int = 0
    sampled_frames: int = 0
    ocr_calls: int = 0
    skipped_unchanged: int = 0
    segments_found: int = 0
    flagged_count: int = 0
    elapsed_sec: float = 0.0
    accel_label: str = "CPU"
    queue_depth: int = 0
    decode_sec: float = 0.0
    ocr_sec: float = 0.0
    refine_sec: float = 0.0
    pass2_calls: int = 0
    pass2_sec: float = 0.0
    workers_used: int = 1
    chunk_count: int = 1
    stage: ExtractionStage = ""
    stage_curr: int = 0
    stage_total: int = 0
    ram_used_mb: int = 0
    ram_limit_mb: int = 2048
    native_core: bool = False

    @property
    def skip_rate_pct(self) -> float:
        if self.sampled_frames == 0:
            return 0.0
        return (self.skipped_unchanged / self.sampled_frames) * 100.0
