"""Dynamic loader and registry for Stage 4 video/mask effect plugins in `Plugs-In/*.py`."""

from __future__ import annotations

import importlib.util
import logging
import sys
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

_REGISTRY_LOCK = threading.Lock()
_PLUGIN_REGISTRY: dict[str, EffectPlugin] | None = None


@dataclass(frozen=True, slots=True)
class EffectControlSpec:
    """Declarative control definition rendered inside Stage 4 Effect Controls."""

    key: str
    label: str
    kind: str  # "checkbox" | "slider" | "timerange" | "scrub"
    default: Any = None
    minimum: float = 0.0
    maximum: float = 100.0
    step: float = 1.0
    scale: float = 1.0
    decimals: int = 0
    suffix: str = ""


@dataclass(frozen=True, slots=True)
class EffectPlugin:
    """Contract satisfied by each effect script inside the `Plugs-In` folder."""

    effect_id: str
    name: str
    category: str
    apply_preview_roi: Callable[[np.ndarray, Any], np.ndarray]
    build_ffmpeg_filter: Callable[[Any], str]
    controls: tuple[EffectControlSpec, ...] = ()
    glsl_fragment: str = ""
    source_path: str = ""


def get_mask_param(mask: Any, key: str, default: Any = None) -> Any:
    """Read an effect parameter from a mask attribute or its custom `params` dict."""
    if hasattr(mask, key):
        return getattr(mask, key)
    params = getattr(mask, "params", None)
    if isinstance(params, dict) and key in params:
        return params[key]
    return default


def set_mask_param(mask: Any, key: str, value: Any) -> None:
    """Write an effect parameter to a mask attribute or its custom `params` dict."""
    if hasattr(mask, key):
        setattr(mask, key, value)
        return
    params = getattr(mask, "params", None)
    if isinstance(params, dict):
        params[key] = value


def get_plugins_dir() -> Path:
    """Return the `Plugs-In` directory (adjacent to exe or bundled in `_MEIPASS` when frozen)."""
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent / "Plugs-In"
        if exe_dir.is_dir():
            return exe_dir
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            bundled = Path(meipass) / "Plugs-In"
            if bundled.is_dir():
                return bundled
        return exe_dir
    return Path(__file__).resolve().parents[2] / "Plugs-In"


def load_effect_plugin(py_path: Path) -> EffectPlugin | None:
    """Import one `.py` effect file from `Plugs-In` and validate its plugin interface."""
    if not py_path.is_file() or py_path.suffix.lower() != ".py" or py_path.name.startswith("_"):
        return None
    mod_name = f"hardsub_plugsin_{py_path.stem}"
    try:
        spec = importlib.util.spec_from_file_location(mod_name, str(py_path))
        if spec is None or spec.loader is None:
            return None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    except Exception as exc:
        logger.warning("Skipping invalid effect plugin %s: %s", py_path.name, exc)
        return None

    effect_id = getattr(module, "EFFECT_ID", None)
    effect_name = getattr(module, "EFFECT_NAME", None)
    category = getattr(module, "EFFECT_CATEGORY", "Video Effects")
    apply_fn = getattr(module, "apply_preview_roi", None)
    ffmpeg_fn = getattr(module, "build_ffmpeg_filter", None)

    if (
        not isinstance(effect_id, str)
        or not effect_id.strip()
        or not isinstance(effect_name, str)
        or not effect_name.strip()
        or not callable(apply_fn)
        or not callable(ffmpeg_fn)
    ):
        logger.warning("Skipping %s: missing EFFECT_ID/EFFECT_NAME/apply_preview_roi/build_ffmpeg_filter", py_path.name)
        return None

    raw_controls = getattr(module, "EFFECT_CONTROLS", ())
    controls = tuple(c for c in raw_controls if isinstance(c, EffectControlSpec))
    glsl_src = getattr(module, "GLSL_FRAGMENT", "")
    if not isinstance(glsl_src, str) or not glsl_src.strip():
        for ext in (".frag", ".glsl"):
            sidecar = py_path.with_suffix(ext)
            if sidecar.is_file():
                glsl_src = sidecar.read_text(encoding="utf-8", errors="replace")
                break
        else:
            glsl_src = ""

    return EffectPlugin(
        effect_id=effect_id.strip(),
        name=effect_name.strip(),
        category=str(category or "Video Effects").strip(),
        apply_preview_roi=apply_fn,
        build_ffmpeg_filter=ffmpeg_fn,
        controls=controls,
        glsl_fragment=glsl_src.strip(),
        source_path=str(py_path),
    )


def discover_effect_plugins(plugins_dir: Path | None = None) -> dict[str, EffectPlugin]:
    """Scan `Plugs-In/*.py` and return all valid plugins keyed by `effect_id`."""
    target = plugins_dir or get_plugins_dir()
    if not target.is_dir():
        return {}
    plugins: dict[str, EffectPlugin] = {}
    for py_file in sorted(target.glob("*.py")):
        plugin = load_effect_plugin(py_file)
        if plugin is not None:
            plugins[plugin.effect_id] = plugin
    return plugins


def get_effect_plugins() -> dict[str, EffectPlugin]:
    """Return the cached effect plugin registry, discovering from `Plugs-In` on first call."""
    global _PLUGIN_REGISTRY
    with _REGISTRY_LOCK:
        if _PLUGIN_REGISTRY is None:
            _PLUGIN_REGISTRY = discover_effect_plugins()
        return dict(_PLUGIN_REGISTRY)


def refresh_effect_plugins(plugins_dir: Path | None = None) -> dict[str, EffectPlugin]:
    """Force a fresh scan of `Plugs-In/*.py` and update the active registry."""
    global _PLUGIN_REGISTRY
    scanned = discover_effect_plugins(plugins_dir)
    with _REGISTRY_LOCK:
        _PLUGIN_REGISTRY = scanned
        return dict(_PLUGIN_REGISTRY)


def get_effect_plugin(effect_id: str) -> EffectPlugin | None:
    """Look up an effect plugin by ID, returning `None` if not registered."""
    if not effect_id:
        return None
    return get_effect_plugins().get(effect_id)
