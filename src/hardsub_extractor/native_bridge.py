"""Python ctypes bridge to `hardsub_native.dll` (C++20 core & RAM governor)."""

from __future__ import annotations

import ctypes
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


class _HS_MemoryStats(ctypes.Structure):
    _fields_ = [
        ("total_phys_mb", ctypes.c_uint64),
        ("avail_phys_mb", ctypes.c_uint64),
        ("process_rss_mb", ctypes.c_uint64),
        ("max_allowed_cap_mb", ctypes.c_uint64),
        ("budget_mb", ctypes.c_uint64),
        ("active_buffer_bytes", ctypes.c_uint64),
    ]


class _HS_ChunkSpec(ctypes.Structure):
    _fields_ = [
        ("chunk_idx", ctypes.c_int32),
        ("start_ms", ctypes.c_int64),
        ("end_ms", ctypes.c_int64),
    ]


class _HS_EventItem(ctypes.Structure):
    _fields_ = [
        ("chunk_idx", ctypes.c_int32),
        ("start_ms", ctypes.c_int64),
        ("end_ms", ctypes.c_int64),
        ("is_blank", ctypes.c_int32),
        ("width", ctypes.c_int32),
        ("height", ctypes.c_int32),
        ("bgr_data", ctypes.POINTER(ctypes.c_uint8)),
        ("data_bytes", ctypes.c_int32),
        ("_internal_slot", ctypes.c_void_p),
    ]


class _HS_StreamProgress(ctypes.Structure):
    _fields_ = [
        ("current_ms", ctypes.c_int64),
        ("sampled_frames", ctypes.c_uint64),
        ("skipped_unchanged", ctypes.c_uint64),
        ("events_emitted", ctypes.c_uint64),
        ("active_buffer_bytes", ctypes.c_uint64),
        ("process_rss_mb", ctypes.c_uint64),
        ("budget_mb", ctypes.c_uint64),
        ("queue_depth", ctypes.c_int32),
        ("active_workers", ctypes.c_int32),
        ("using_hwaccel", ctypes.c_int32),
        ("finished", ctypes.c_int32),
        ("has_error", ctypes.c_int32),
    ]


class _HS_MaskDesc(ctypes.Structure):
    _fields_ = [
        ("x", ctypes.c_float),
        ("y", ctypes.c_float),
        ("w", ctypes.c_float),
        ("h", ctypes.c_float),
        ("blur_sigma", ctypes.c_float),
        ("feather", ctypes.c_float),
        ("opacity", ctypes.c_float),
        ("enabled", ctypes.c_int32),
        ("effect_id", ctypes.c_char_p),
        ("params", ctypes.c_float * 4),
    ]


@dataclass(frozen=True)
class NativeMemoryStats:
    total_phys_mb: int
    avail_phys_mb: int
    process_rss_mb: int
    max_allowed_cap_mb: int
    budget_mb: int
    active_buffer_bytes: int = 0


@dataclass(frozen=True)
class NativeStreamProgress:
    current_ms: int
    sampled_frames: int
    skipped_unchanged: int
    events_emitted: int
    active_buffer_bytes: int
    process_rss_mb: int
    budget_mb: int
    queue_depth: int
    active_workers: int
    using_hwaccel: bool
    finished: bool
    has_error: bool


def find_native_dll() -> Path | None:
    """Locate `hardsub_native.dll` in frozen app bundle or repo package `bin/`."""
    candidates: list[Path] = []
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        candidates.extend(
            [
                exe_dir / "hardsub_native.dll",
                exe_dir / "hardsub_extractor" / "bin" / "hardsub_native.dll",
            ]
        )
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            mp = Path(meipass)
            candidates.extend(
                [
                    mp / "hardsub_native.dll",
                    mp / "hardsub_extractor" / "bin" / "hardsub_native.dll",
                ]
            )
    here = Path(__file__).resolve().parent
    candidates.extend(
        [
            here / "bin" / "hardsub_native.dll",
            Path.cwd() / "src" / "hardsub_extractor" / "bin" / "hardsub_native.dll",
        ]
    )
    for c in candidates:
        if c.is_file():
            return c
    return None


_DLL_LOCK = threading.Lock()
_LOADED_DLL: Any = None
_LOAD_ATTEMPTED = False


def _load_dll() -> Any | None:
    global _LOADED_DLL, _LOAD_ATTEMPTED
    if _LOAD_ATTEMPTED:
        return _LOADED_DLL
    with _DLL_LOCK:
        if _LOAD_ATTEMPTED:
            return _LOADED_DLL
        _LOAD_ATTEMPTED = True
        if sys.platform != "win32":
            return None
        path = find_native_dll()
        if path is None:
            return None
        try:
            lib = ctypes.CDLL(str(path))
            _configure_signatures(lib)
            _LOADED_DLL = lib
        except OSError:
            _LOADED_DLL = None
        return _LOADED_DLL


def _configure_signatures(lib: Any) -> None:
    u8p = ctypes.POINTER(ctypes.c_uint8)
    i32p = ctypes.POINTER(ctypes.c_int32)

    lib.hs_get_memory_stats.argtypes = [ctypes.c_uint64, ctypes.POINTER(_HS_MemoryStats)]
    lib.hs_get_memory_stats.restype = ctypes.c_int

    lib.hs_clamp_ram_budget_mb.argtypes = [ctypes.c_uint64]
    lib.hs_clamp_ram_budget_mb.restype = ctypes.c_uint64

    lib.hs_subtitle_mask_dims.argtypes = [ctypes.c_int, ctypes.c_int, i32p, i32p]
    lib.hs_subtitle_mask_dims.restype = None

    lib.hs_build_subtitle_mask.argtypes = [
        u8p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        u8p,
        i32p,
        i32p,
    ]
    lib.hs_build_subtitle_mask.restype = ctypes.c_int

    lib.hs_has_subtitle_like_content.argtypes = [u8p, ctypes.c_int, ctypes.c_int, ctypes.c_double]
    lib.hs_has_subtitle_like_content.restype = ctypes.c_int

    lib.hs_measure_mask_change.argtypes = [u8p, u8p, ctypes.c_int]
    lib.hs_measure_mask_change.restype = ctypes.c_double

    lib.hs_measure_mask_change_stable.argtypes = [u8p, u8p, ctypes.c_int, ctypes.c_int]
    lib.hs_measure_mask_change_stable.restype = ctypes.c_double

    lib.hs_compute_sharpness.argtypes = [u8p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.hs_compute_sharpness.restype = ctypes.c_double

    lib.hs_stream_open.argtypes = [
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.POINTER(_HS_ChunkSpec),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_uint64,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_char_p,
    ]
    lib.hs_stream_open.restype = ctypes.c_void_p

    lib.hs_stream_request_stop.argtypes = [ctypes.c_void_p]
    lib.hs_stream_request_stop.restype = None

    lib.hs_stream_set_paused.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.hs_stream_set_paused.restype = None

    lib.hs_stream_next_event.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_HS_EventItem),
        ctypes.c_int,
    ]
    lib.hs_stream_next_event.restype = ctypes.c_int

    lib.hs_stream_release_event.argtypes = [ctypes.c_void_p, ctypes.POINTER(_HS_EventItem)]
    lib.hs_stream_release_event.restype = None

    lib.hs_stream_get_progress.argtypes = [ctypes.c_void_p, ctypes.POINTER(_HS_StreamProgress)]
    lib.hs_stream_get_progress.restype = ctypes.c_int

    lib.hs_stream_close.argtypes = [ctypes.c_void_p]
    lib.hs_stream_close.restype = None

    lib.hs_composite_masks_bgr.argtypes = [
        u8p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        u8p,
        ctypes.c_int,
        ctypes.POINTER(_HS_MaskDesc),
        ctypes.c_int,
    ]
    lib.hs_composite_masks_bgr.restype = ctypes.c_int

    lib.hs_gl_create.argtypes = []
    lib.hs_gl_create.restype = ctypes.c_void_p

    lib.hs_gl_destroy.argtypes = [ctypes.c_void_p]
    lib.hs_gl_destroy.restype = None

    lib.hs_gl_is_ready.argtypes = [ctypes.c_void_p]
    lib.hs_gl_is_ready.restype = ctypes.c_int

    lib.hs_gl_last_error.argtypes = [ctypes.c_void_p]
    lib.hs_gl_last_error.restype = ctypes.c_char_p

    lib.hs_gl_compile_effect.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p]
    lib.hs_gl_compile_effect.restype = ctypes.c_int

    lib.hs_gl_upload_bgr_frame.argtypes = [
        ctypes.c_void_p,
        u8p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.hs_gl_upload_bgr_frame.restype = ctypes.c_int

    lib.hs_gl_render_composite.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(_HS_MaskDesc),
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
    ]
    lib.hs_gl_render_composite.restype = ctypes.c_int


def is_native_available() -> bool:
    """Return True when `hardsub_native.dll` loaded cleanly."""
    return _load_dll() is not None


def _fallback_memory_stats(requested_budget_mb: int = 0) -> NativeMemoryStats:
    total_mb = 4096
    avail_mb = 2048
    if sys.platform == "win32":
        class _MS(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        ms = _MS(dwLength=ctypes.sizeof(_MS))
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
            total_mb = max(1024, int(ms.ullTotalPhys // (1024 * 1024)))
            avail_mb = max(256, int(ms.ullAvailPhys // (1024 * 1024)))
    cap_mb = max(512, total_mb // 2)
    budget = min(2048, cap_mb) if requested_budget_mb <= 0 else max(512, min(cap_mb, int(requested_budget_mb)))
    return NativeMemoryStats(
        total_phys_mb=total_mb,
        avail_phys_mb=avail_mb,
        process_rss_mb=0,
        max_allowed_cap_mb=cap_mb,
        budget_mb=budget,
        active_buffer_bytes=0,
    )


def get_memory_stats(requested_budget_mb: int = 0) -> NativeMemoryStats:
    """Query physical RAM, process RSS, and enforced 50% max RAM cap."""
    lib = _load_dll()
    if lib is None:
        return _fallback_memory_stats(requested_budget_mb)
    out = _HS_MemoryStats()
    rc = lib.hs_get_memory_stats(max(0, int(requested_budget_mb)), ctypes.byref(out))
    if rc != 0:
        return _fallback_memory_stats(requested_budget_mb)
    return NativeMemoryStats(
        total_phys_mb=int(out.total_phys_mb),
        avail_phys_mb=int(out.avail_phys_mb),
        process_rss_mb=int(out.process_rss_mb),
        max_allowed_cap_mb=int(out.max_allowed_cap_mb),
        budget_mb=int(out.budget_mb),
        active_buffer_bytes=int(out.active_buffer_bytes),
    )


def clamp_ram_budget_mb(requested_mb: int) -> int:
    """Clamp requested RAM cap into [512 MB, 50% physical system RAM]."""
    lib = _load_dll()
    if lib is None:
        return _fallback_memory_stats(requested_mb).budget_mb
    return int(lib.hs_clamp_ram_budget_mb(max(0, int(requested_mb))))


def native_build_subtitle_mask(roi_bgr: np.ndarray) -> np.ndarray | None:
    lib = _load_dll()
    if lib is None or roi_bgr is None or roi_bgr.ndim != 3 or roi_bgr.shape[2] != 3 or roi_bgr.size == 0:
        return None
    src = np.ascontiguousarray(roi_bgr, dtype=np.uint8)
    h, w = int(src.shape[0]), int(src.shape[1])
    stride = int(src.strides[0]) if h > 1 else w * 3
    sw = ctypes.c_int32(0)
    sh = ctypes.c_int32(0)
    lib.hs_subtitle_mask_dims(w, h, ctypes.byref(sw), ctypes.byref(sh))
    out = np.empty((sh.value, sw.value), dtype=np.uint8)
    rc = lib.hs_build_subtitle_mask(
        src.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        w,
        h,
        stride,
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        ctypes.byref(sw),
        ctypes.byref(sh),
    )
    return out if rc == 0 else None


def native_has_subtitle_like_content(mask: np.ndarray, *, min_ratio: float = 0.004) -> bool | None:
    lib = _load_dll()
    if lib is None or mask is None or mask.ndim != 2 or mask.size == 0:
        return None
    src = np.ascontiguousarray(mask, dtype=np.uint8)
    rc = lib.hs_has_subtitle_like_content(
        src.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        int(src.shape[1]),
        int(src.shape[0]),
        float(min_ratio),
    )
    return bool(rc)


def native_measure_mask_change(prev_mask: np.ndarray, curr_mask: np.ndarray) -> float | None:
    lib = _load_dll()
    if lib is None or prev_mask.shape != curr_mask.shape or prev_mask.size == 0:
        return None
    p = np.ascontiguousarray(prev_mask, dtype=np.uint8)
    c = np.ascontiguousarray(curr_mask, dtype=np.uint8)
    return float(
        lib.hs_measure_mask_change(
            p.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            int(p.size),
        )
    )


def native_measure_mask_change_stable(prev_mask: np.ndarray, curr_mask: np.ndarray) -> float | None:
    lib = _load_dll()
    if lib is None or prev_mask.shape != curr_mask.shape or prev_mask.ndim != 2 or prev_mask.size == 0:
        return None
    p = np.ascontiguousarray(prev_mask, dtype=np.uint8)
    c = np.ascontiguousarray(curr_mask, dtype=np.uint8)
    return float(
        lib.hs_measure_mask_change_stable(
            p.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            int(p.shape[1]),
            int(p.shape[0]),
        )
    )


def native_compute_sharpness(roi_bgr: np.ndarray) -> float | None:
    lib = _load_dll()
    if lib is None or roi_bgr is None or roi_bgr.ndim != 3 or roi_bgr.shape[2] != 3 or roi_bgr.size == 0:
        return None
    src = np.ascontiguousarray(roi_bgr, dtype=np.uint8)
    h, w = int(src.shape[0]), int(src.shape[1])
    stride = int(src.strides[0]) if h > 1 else w * 3
    return float(
        lib.hs_compute_sharpness(
            src.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            w,
            h,
            stride,
        )
    )


class NativeEventStream:
    """Bounded C++ multi-chunk FFmpeg decode + mask-event streaming session."""

    def __init__(
        self,
        *,
        ffmpeg_bin: str,
        video_path: str,
        chunks: list[tuple[int, int]],
        crop_x: int,
        crop_y: int,
        crop_w: int,
        crop_h: int,
        out_w: int,
        out_h: int,
        sample_fps: float,
        mask_diff_thr: float,
        ram_budget_mb: int,
        use_hwaccel: bool = False,
        hw_flags: list[str] | None = None,
        hw_name: str = "",
    ) -> None:
        lib = _load_dll()
        if lib is None:
            raise RuntimeError("hardsub_native.dll is unavailable")
        self._lib = lib
        self._closed = False
        self._lock = threading.Lock()

        spec_arr = (_HS_ChunkSpec * len(chunks))()
        for i, (cs, ce) in enumerate(chunks):
            spec_arr[i] = _HS_ChunkSpec(chunk_idx=i, start_ms=int(cs), end_ms=int(ce))

        flags_joined = "\n".join(hw_flags or []).encode("utf-8")
        self._handle = lib.hs_stream_open(
            ffmpeg_bin.encode("utf-8"),
            video_path.encode("utf-8"),
            spec_arr,
            len(chunks),
            int(crop_x),
            int(crop_y),
            int(crop_w),
            int(crop_h),
            int(out_w),
            int(out_h),
            float(sample_fps),
            float(mask_diff_thr),
            max(0, int(ram_budget_mb)),
            1 if use_hwaccel else 0,
            flags_joined,
            hw_name.encode("utf-8"),
        )
        if not self._handle:
            raise RuntimeError("Failed to open C++ native extraction stream")

    def request_stop(self) -> None:
        if not self._closed and self._handle:
            self._lib.hs_stream_request_stop(self._handle)

    def set_paused(self, paused: bool) -> None:
        if not self._closed and self._handle:
            self._lib.hs_stream_set_paused(self._handle, 1 if paused else 0)

    def next_event(self, timeout_ms: int = 100) -> tuple[str, tuple[int, int, int, np.ndarray | None] | None]:
        """Poll next event. Returns ('event', payload) | ('timeout', None) | ('done', None)."""
        if self._closed or not self._handle:
            return "done", None
        ev = _HS_EventItem()
        rc = self._lib.hs_stream_next_event(self._handle, ctypes.byref(ev), int(timeout_ms))
        if rc == 0:
            return "timeout", None
        if rc != 1:
            return "done", None
        try:
            roi_img: np.ndarray | None = None
            if not ev.is_blank and ev.bgr_data and ev.data_bytes > 0 and ev.width > 0 and ev.height > 0:
                buf = (ctypes.c_uint8 * ev.data_bytes).from_address(
                    ctypes.addressof(ev.bgr_data.contents)
                )
                roi_img = np.array(buf, dtype=np.uint8, copy=True).reshape((ev.height, ev.width, 3))
            payload = (int(ev.chunk_idx), int(ev.start_ms), int(ev.end_ms), roi_img)
            return "event", payload
        finally:
            self._lib.hs_stream_release_event(self._handle, ctypes.byref(ev))

    def get_progress(self) -> NativeStreamProgress | None:
        if self._closed or not self._handle:
            return None
        prog = _HS_StreamProgress()
        rc = self._lib.hs_stream_get_progress(self._handle, ctypes.byref(prog))
        if rc != 0:
            return None
        return NativeStreamProgress(
            current_ms=int(prog.current_ms),
            sampled_frames=int(prog.sampled_frames),
            skipped_unchanged=int(prog.skipped_unchanged),
            events_emitted=int(prog.events_emitted),
            active_buffer_bytes=int(prog.active_buffer_bytes),
            process_rss_mb=int(prog.process_rss_mb),
            budget_mb=int(prog.budget_mb),
            queue_depth=int(prog.queue_depth),
            active_workers=int(prog.active_workers),
            using_hwaccel=bool(prog.using_hwaccel),
            finished=bool(prog.finished),
            has_error=bool(prog.has_error),
        )

    def close(self) -> None:
        with self._lock:
            if not self._closed and self._handle:
                self._closed = True
                self._lib.hs_stream_close(self._handle)
                self._handle = None

    def __enter__(self) -> NativeEventStream:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


def _pack_mask_descs(
    masks: list[Any], time_ms: int
) -> tuple[ctypes.Array[_HS_MaskDesc] | None, int, list[bytes]]:
    active: list[Any] = []
    for m in masks:
        is_act = getattr(m, "is_active_at", None)
        if callable(is_act):
            if not is_act(time_ms):
                continue
        elif not (getattr(m, "enabled", True) and getattr(m, "has_blur", True)):
            continue
        active.append(m.clamped() if callable(getattr(m, "clamped", None)) else m)
    if not active:
        return None, 0, []

    keep_alive: list[bytes] = []
    arr = (_HS_MaskDesc * len(active))()
    for i, m in enumerate(active):
        eff = str(getattr(m, "effect_id", "gaussian_blur") or "gaussian_blur").encode("utf-8")
        keep_alive.append(eff)
        p_dict = getattr(m, "params", None) or {}
        p_arr = (ctypes.c_float * 4)(
            float(p_dict.get("param0", getattr(m, "blur_sigma", 12.0))),
            float(p_dict.get("param1", getattr(m, "feather", 4))),
            float(p_dict.get("param2", getattr(m, "opacity", 0.95))),
            float(p_dict.get("param3", 0.0)),
        )
        arr[i] = _HS_MaskDesc(
            x=float(getattr(m, "x", 0.0)),
            y=float(getattr(m, "y", 0.0)),
            w=float(getattr(m, "w", 0.2)),
            h=float(getattr(m, "h", 0.1)),
            blur_sigma=float(getattr(m, "blur_sigma", 12.0)),
            feather=float(getattr(m, "feather", 4.0)),
            opacity=float(getattr(m, "opacity", 0.95)),
            enabled=1,
            effect_id=eff,
            params=p_arr,
        )
    return arr, len(active), keep_alive


def native_composite_masks_bgr(
    frame_bgr: np.ndarray,
    masks: list[Any],
    time_ms: int,
) -> np.ndarray | None:
    """Fast C++ separable-box mask blur/feather/opacity compositor (fallback / export helper)."""
    lib = _load_dll()
    if (
        lib is None
        or frame_bgr is None
        or frame_bgr.ndim != 3
        or frame_bgr.shape[2] != 3
        or frame_bgr.size == 0
    ):
        return None
    src = np.ascontiguousarray(frame_bgr, dtype=np.uint8)
    h, w = int(src.shape[0]), int(src.shape[1])
    stride = int(src.strides[0]) if h > 1 else w * 3
    arr, cnt, _keep = _pack_mask_descs(masks, time_ms)
    if cnt == 0 or arr is None:
        return src.copy()
    out = np.empty_like(src)
    out_stride = int(out.strides[0]) if h > 1 else w * 3
    rc = lib.hs_composite_masks_bgr(
        src.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        w,
        h,
        stride,
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        out_stride,
        arr,
        cnt,
    )
    return out if rc == 0 else None


class NativeGLCompositor:
    """Wrapper around C++ OpenGL 3.3 Core + GLSL shader compositor (inside current GL context)."""

    def __init__(self) -> None:
        self._lib = _load_dll()
        self._handle: ctypes.c_void_p | None = None
        if self._lib is not None:
            h = self._lib.hs_gl_create()
            if h:
                self._handle = h

    @property
    def ready(self) -> bool:
        return bool(self._lib and self._handle and self._lib.hs_gl_is_ready(self._handle))

    @property
    def last_error(self) -> str:
        if not self._lib or not self._handle:
            return "Native DLL or GL context unavailable"
        raw = self._lib.hs_gl_last_error(self._handle)
        return raw.decode("utf-8", errors="replace") if raw else ""

    def compile_effect(self, effect_id: str, fragment_glsl: str) -> bool:
        if not self.ready or not effect_id or not fragment_glsl:
            return False
        rc = self._lib.hs_gl_compile_effect(
            self._handle,
            effect_id.encode("utf-8"),
            fragment_glsl.encode("utf-8"),
        )
        return rc == 0

    def upload_frame(self, frame_bgr: np.ndarray) -> bool:
        if (
            not self.ready
            or frame_bgr is None
            or frame_bgr.ndim != 3
            or frame_bgr.shape[2] != 3
            or frame_bgr.size == 0
        ):
            return False
        src = np.ascontiguousarray(frame_bgr, dtype=np.uint8)
        h, w = int(src.shape[0]), int(src.shape[1])
        stride = int(src.strides[0]) if h > 1 else w * 3
        rc = self._lib.hs_gl_upload_bgr_frame(
            self._handle,
            src.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            w,
            h,
            stride,
        )
        return rc == 0

    def render(
        self,
        *,
        target_fbo: int,
        vp_x: int,
        vp_y: int,
        vp_w: int,
        vp_h: int,
        masks: list[Any],
        time_ms: int,
        bg_rgb: tuple[float, float, float] = (0.063, 0.063, 0.071),
    ) -> bool:
        if not self.ready:
            return False
        arr, cnt, _keep = _pack_mask_descs(masks, time_ms)
        rc = self._lib.hs_gl_render_composite(
            self._handle,
            int(target_fbo),
            int(vp_x),
            int(vp_y),
            int(vp_w),
            int(vp_h),
            arr,
            cnt,
            float(bg_rgb[0]),
            float(bg_rgb[1]),
            float(bg_rgb[2]),
        )
        return rc == 0

    def close(self) -> None:
        if self._lib is not None and self._handle is not None:
            self._lib.hs_gl_destroy(self._handle)
            self._handle = None
